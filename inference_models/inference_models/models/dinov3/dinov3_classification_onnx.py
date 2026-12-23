from threading import Lock
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from inference_models import (
    ClassificationModel,
    ClassificationPrediction,
    MultiLabelClassificationModel,
    MultiLabelClassificationPrediction,
)
from inference_models.configuration import (
    DEFAULT_DEVICE,
    INFERENCE_MODELS_CLASSIFICATION_STRETCH_ANTIALIAS,
    INFERENCE_MODELS_DINOV3_DEFAULT_CONFIDENCE,
)
from inference_models.developer_tools import align_device_with_onnx_session
from inference_models.entities import ColorFormat, Confidence
from inference_models.errors import (
    CorruptedModelPackageError,
    EnvironmentConfigurationError,
    MissingDependencyError,
)
from inference_models.models.auto_loaders.entities import PreProcessingOverrides
from inference_models.models.base.image_embeddings import (
    OnnxClassifierEmbeddings,
    configure_onnx_embeddings,
    load_classifier_session,
)
from inference_models.models.base.types import PreprocessedInputs
from inference_models.models.common.model_packages import get_model_package_contents
from inference_models.models.common.onnx import (
    run_onnx_session_with_batch_size_limit,
    set_onnx_execution_provider_defaults,
)
from inference_models.models.common.roboflow.model_packages import (
    InferenceConfig,
    ResizeMode,
    parse_class_names_file,
    parse_inference_config,
)
from inference_models.models.common.roboflow.post_processing import ConfidenceFilter
from inference_models.models.common.roboflow.pre_processing import (
    pre_process_network_input,
)
from inference_models.models.common.streams import get_cuda_stream, use_cuda_stream
from inference_models.utils.onnx_introspection import (
    get_selected_onnx_execution_providers,
)
from inference_models.weights_providers.entities import RecommendedParameters

try:
    import onnxruntime
except ImportError as import_error:
    raise MissingDependencyError(
        message="Running DinoV3 model with ONNX backend requires pycuda installation, which is brought with "
        "`onnx-*` extras of `inference-models` library. If you see this error running locally, "
        "please follow our installation guide: https://inference-models.roboflow.com/getting-started/installation/"
        " If you see this error using Roboflow infrastructure, make sure the service you use does support the "
        f"model, You can also contact Roboflow to get support."
        "Additionally - if AutoModel.from_pretrained(...) "
        f"automatically selects model package which does not match your environment - that's a serious problem and "
        f"we will really appreciate letting us know - https://github.com/roboflow/inference/issues",
        help_url="https://inference-models.roboflow.com/errors/runtime-environment/#missingdependencyerror",
    ) from import_error


class DinoV3ForClassificationOnnx(
    OnnxClassifierEmbeddings, ClassificationModel[torch.Tensor, torch.Tensor]
):

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        onnx_execution_providers: Optional[List[Union[str, tuple]]] = None,
        default_onnx_trt_options: bool = True,
        device: torch.device = DEFAULT_DEVICE,
        **kwargs,
    ) -> "DinoV3ForClassificationOnnx":
        if onnx_execution_providers is None:
            onnx_execution_providers = get_selected_onnx_execution_providers()  # type: ignore
        if not onnx_execution_providers:
            raise EnvironmentConfigurationError(
                message=f"Could not initialize model - selected backend is ONNX which requires execution provider to "
                f"be specified - explicitly in `from_pretrained(...)` method or via env variable "
                f"`ONNXRUNTIME_EXECUTION_PROVIDERS`. If you run model locally - adjust your setup, otherwise "
                f"contact the platform support.",
                help_url="https://inference-models.roboflow.com/errors/runtime-environment/#environmentconfigurationerror",
            )
        onnx_execution_providers = set_onnx_execution_provider_defaults(
            providers=onnx_execution_providers,
            model_package_path=model_name_or_path,
            device=device,
            default_onnx_trt_options=default_onnx_trt_options,
        )

        required_files = ["class_names.txt", "inference_config.json"]
        weights_file = "weights.onnx"
        model_package_content = get_model_package_contents(
            model_package_dir=model_name_or_path,
            elements=required_files + [weights_file],
        )

        class_names = parse_class_names_file(
            class_names_path=model_package_content["class_names.txt"]
        )
        inference_config = parse_inference_config(
            config_path=model_package_content["inference_config.json"],
            antialias_stretch_shrink=INFERENCE_MODELS_CLASSIFICATION_STRETCH_ANTIALIAS,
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
                    "DinoV3Classification model running with ONNX backend was trained with `fit-longer-edge` input "
                    "resize mode. This transform cannot be applied properly for  models with input dimensions "
                    "fixed during weights export. To ensure interoperability, `stretch` resize mode "
                    "will be used instead. If model was trained on Roboflow platform, we recommend using "
                    "preprocessing method different that `fit-longer-edge`.",
                )
            },
        )

        if (
            not inference_config.post_processing
            or inference_config.post_processing.type != "softmax"
        ):
            raise CorruptedModelPackageError(
                message="Expected Softmax to be the post-processing",
                help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
            )

        session, embedding_info, embedding_path = load_classifier_session(
            source_path=model_package_content[weights_file],
            providers=onnx_execution_providers,
            required_capabilities=kwargs.get("required_capabilities"),
            output_type=kwargs.get("output_type", "feature_vector"),
        )
        device = align_device_with_onnx_session(session=session, device=device)
        input_shape = session.get_inputs()[0].shape
        input_batch_size = input_shape[0]
        if isinstance(input_batch_size, str):
            input_batch_size = None
        input_name = session.get_inputs()[0].name

        model = cls(
            session=session,
            input_name=input_name,
            inference_config=inference_config,
            class_names=class_names,
            device=device,
            input_batch_size=input_batch_size,
        )

        return configure_onnx_embeddings(
            model,
            model_package_content[weights_file],
            onnx_execution_providers,
            embedding_info,
            embedding_path,
            output_type=kwargs.get("output_type", "feature_vector"),
        )

    def __init__(
        self,
        session: onnxruntime.InferenceSession,
        input_name: str,
        inference_config: InferenceConfig,
        class_names: List[str],
        device: torch.device,
        input_batch_size: Optional[int],
    ):
        self._session = session
        self._input_name = input_name
        self._inference_config = inference_config
        self._class_names = class_names
        self._device = device
        self._input_batch_size = input_batch_size
        self._session_thread_lock = Lock()

    @property
    def class_names(self) -> List[str]:
        return self._class_names

    def pre_process(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        input_color_format: Optional[ColorFormat] = None,
        image_size: Optional[Tuple[int, int]] = None,
        pre_processing_overrides: Optional[PreProcessingOverrides] = None,
        **kwargs,
    ) -> torch.Tensor:
        pre_process_stream = self._pre_process_stream
        with use_cuda_stream(pre_process_stream):
            pre_processed_images = pre_process_network_input(
                images=images,
                image_pre_processing=self._inference_config.image_pre_processing,
                network_input=self._inference_config.network_input,
                target_device=self._device,
                input_color_format=input_color_format,
                image_size_wh=image_size,
                pre_processing_overrides=pre_processing_overrides,
            )[0]
        if pre_process_stream is not None:
            pre_process_stream.synchronize()
        return pre_processed_images

    def forward(
        self, pre_processed_images: PreprocessedInputs, **kwargs  # type: ignore
    ) -> torch.Tensor:
        with self._session_thread_lock:
            return run_onnx_session_with_batch_size_limit(
                session=self._session,
                inputs={self._input_name: pre_processed_images},  # type: ignore
                min_batch_size=self._input_batch_size,
                max_batch_size=self._input_batch_size,
                stream=self._inference_stream,
            )[0]

    def post_process(
        self,
        model_results: torch.Tensor,
        **kwargs,
    ) -> ClassificationPrediction:
        post_process_stream = self._post_process_stream
        with use_cuda_stream(post_process_stream):
            if post_process_stream is not None:
                model_results.record_stream(post_process_stream)
            if (
                self._inference_config.post_processing
                and self._inference_config.post_processing.fused
            ):
                confidence = model_results
            else:
                confidence = torch.nn.functional.softmax(model_results, dim=-1)
            results = ClassificationPrediction(
                class_id=confidence.argmax(dim=-1),
                confidence=confidence,
            )
        if post_process_stream is not None:
            post_process_stream.synchronize()
        return results

    @property
    def _pre_process_stream(self) -> Optional[torch.cuda.Stream]:
        return get_cuda_stream(device=self._device, purpose="pre-processing")

    @property
    def _post_process_stream(self) -> Optional[torch.cuda.Stream]:
        return get_cuda_stream(device=self._device, purpose="post-processing")

    @property
    def _inference_stream(self) -> Optional[torch.cuda.Stream]:
        return get_cuda_stream(device=self._device, purpose="inference")


class DinoV3ForMultiLabelClassificationOnnx(
    OnnxClassifierEmbeddings, MultiLabelClassificationModel[torch.Tensor, torch.Tensor]
):

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        onnx_execution_providers: Optional[List[Union[str, tuple]]] = None,
        default_onnx_trt_options: bool = True,
        device: torch.device = DEFAULT_DEVICE,
        recommended_parameters: Optional[RecommendedParameters] = None,
        **kwargs,
    ) -> "DinoV3ForMultiLabelClassificationOnnx":
        if onnx_execution_providers is None:
            onnx_execution_providers = get_selected_onnx_execution_providers()  # type: ignore
        if not onnx_execution_providers:
            raise EnvironmentConfigurationError(
                message=f"Could not initialize model - selected backend is ONNX which requires execution provider to "
                f"be specified - explicitly in `from_pretrained(...)` method or via env variable "
                f"`ONNXRUNTIME_EXECUTION_PROVIDERS`. If you run model locally - adjust your setup, otherwise "
                f"contact the platform support.",
                help_url="https://inference-models.roboflow.com/errors/runtime-environment/#environmentconfigurationerror",
            )
        onnx_execution_providers = set_onnx_execution_provider_defaults(
            providers=onnx_execution_providers,
            model_package_path=model_name_or_path,
            device=device,
            default_onnx_trt_options=default_onnx_trt_options,
        )

        required_files = ["class_names.txt", "inference_config.json"]
        weights_file = "weights.onnx"
        model_package_content = get_model_package_contents(
            model_package_dir=model_name_or_path,
            elements=required_files + [weights_file],
        )

        class_names = parse_class_names_file(
            class_names_path=model_package_content["class_names.txt"]
        )
        inference_config = parse_inference_config(
            config_path=model_package_content["inference_config.json"],
            antialias_stretch_shrink=INFERENCE_MODELS_CLASSIFICATION_STRETCH_ANTIALIAS,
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
                    "DinoV3MultiLabelClassification model running with ONNX backend was trained with "
                    "`fit-longer-edge` input resize mode. This transform cannot be applied properly for "
                    "models with input dimensions fixed during weights export. To ensure interoperability, `stretch` "
                    "resize mode will be used instead. If model was trained on Roboflow platform, "
                    "we recommend using preprocessing method different that `fit-longer-edge`.",
                )
            },
        )

        if (
            inference_config.post_processing
            and inference_config.post_processing.type != "sigmoid"
        ):
            raise CorruptedModelPackageError(
                message="Expected Sigmoid to be the post-processing",
                help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
            )

        session, embedding_info, embedding_path = load_classifier_session(
            source_path=model_package_content[weights_file],
            providers=onnx_execution_providers,
            required_capabilities=kwargs.get("required_capabilities"),
            output_type=kwargs.get("output_type", "feature_vector"),
        )
        device = align_device_with_onnx_session(session=session, device=device)
        input_shape = session.get_inputs()[0].shape
        input_batch_size = input_shape[0]
        if isinstance(input_batch_size, str):
            input_batch_size = None
        input_name = session.get_inputs()[0].name

        model = cls(
            session=session,
            input_name=input_name,
            inference_config=inference_config,
            class_names=class_names,
            device=device,
            input_batch_size=input_batch_size,
            recommended_parameters=recommended_parameters,
        )

        return configure_onnx_embeddings(
            model,
            model_package_content[weights_file],
            onnx_execution_providers,
            embedding_info,
            embedding_path,
            output_type=kwargs.get("output_type", "feature_vector"),
        )

    def __init__(
        self,
        session: onnxruntime.InferenceSession,
        input_name: str,
        inference_config: InferenceConfig,
        class_names: List[str],
        device: torch.device,
        input_batch_size: Optional[int],
        recommended_parameters: Optional[RecommendedParameters] = None,
    ):
        self._session = session
        self._input_name = input_name
        self._inference_config = inference_config
        self._class_names = class_names
        self._device = device
        self._input_batch_size = input_batch_size
        self._session_thread_lock = Lock()
        self.recommended_parameters = recommended_parameters

    @property
    def class_names(self) -> List[str]:
        return self._class_names

    def pre_process(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        input_color_format: Optional[ColorFormat] = None,
        image_size: Optional[Tuple[int, int]] = None,
        **kwargs,
    ) -> torch.Tensor:
        pre_process_stream = self._pre_process_stream
        with use_cuda_stream(pre_process_stream):
            pre_processed_images = pre_process_network_input(
                images=images,
                image_pre_processing=self._inference_config.image_pre_processing,
                network_input=self._inference_config.network_input,
                target_device=self._device,
                input_color_format=input_color_format,
                image_size_wh=image_size,
            )[0]
        if pre_process_stream is not None:
            pre_process_stream.synchronize()
        return pre_processed_images

    def forward(
        self, pre_processed_images: PreprocessedInputs, **kwargs  # type: ignore
    ) -> torch.Tensor:
        with self._session_thread_lock:
            return run_onnx_session_with_batch_size_limit(
                session=self._session,
                inputs={self._input_name: pre_processed_images},  # type: ignore
                min_batch_size=self._input_batch_size,
                max_batch_size=self._input_batch_size,
                stream=self._inference_stream,
            )[0]

    def post_process(
        self,
        model_results: torch.Tensor,
        confidence: Confidence = "default",
        **kwargs,
    ) -> List[MultiLabelClassificationPrediction]:
        confidence_filter = ConfidenceFilter(
            confidence=confidence,
            recommended_parameters=self.recommended_parameters,
            default_confidence=INFERENCE_MODELS_DINOV3_DEFAULT_CONFIDENCE,
        )
        threshold = confidence_filter.get_threshold(self.class_names)
        if isinstance(threshold, torch.Tensor):
            threshold = threshold.to(
                dtype=model_results.dtype, device=model_results.device
            )
        post_process_stream = self._post_process_stream
        with use_cuda_stream(post_process_stream):
            if post_process_stream is not None:
                model_results.record_stream(post_process_stream)
            if (
                self._inference_config.post_processing
                and self._inference_config.post_processing.fused
            ):
                model_results = model_results
            else:
                model_results = torch.nn.functional.sigmoid(model_results)
            results = []
            for batch_element_confidence in model_results:
                predicted_classes = torch.argwhere(
                    batch_element_confidence >= threshold
                ).squeeze(dim=-1)
                results.append(
                    MultiLabelClassificationPrediction(
                        class_ids=predicted_classes,
                        confidence=batch_element_confidence,
                    )
                )
        if post_process_stream is not None:
            post_process_stream.synchronize()
        return results

    @property
    def _pre_process_stream(self) -> Optional[torch.cuda.Stream]:
        return get_cuda_stream(device=self._device, purpose="pre-processing")

    @property
    def _post_process_stream(self) -> Optional[torch.cuda.Stream]:
        return get_cuda_stream(device=self._device, purpose="post-processing")

    @property
    def _inference_stream(self) -> Optional[torch.cuda.Stream]:
        return get_cuda_stream(device=self._device, purpose="inference")
