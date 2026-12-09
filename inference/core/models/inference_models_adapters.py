import base64
import io
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from contextlib import ExitStack, closing
from inspect import Parameter, signature
from io import BytesIO
from threading import local
from time import perf_counter
from typing import Any, Deque, Dict, List, Optional, Tuple, Union
from uuid import uuid4
from weakref import finalize

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_utils

from inference.core.entities.requests import (
    ClassificationInferenceRequest,
    InferenceRequest,
)
from inference.core.entities.requests.action_recognition import (
    ActionRecognitionInferenceRequest,
)
from inference.core.entities.responses.action_recognition import (
    ActionRecognitionInferenceResponse,
    ActionRecognitionPrediction,
)
from inference.core.entities.responses.embeddings import ImageEmbeddingResponse
from inference.core.entities.responses.inference import (
    AnomalyDetectionResponse,
    AnomalyMapPayload,
    ClassificationInferenceResponse,
    InferenceResponse,
    InferenceResponseImage,
    InferenceResponseImageDC,
    InstanceSegmentationInferenceResponse,
    InstanceSegmentationInferenceResponseDC,
    InstanceSegmentationPrediction,
    InstanceSegmentationPredictionDC,
    InstanceSegmentationRLEPrediction,
    Keypoint,
    KeypointsDetectionInferenceResponse,
    KeypointsPrediction,
    LMMInferenceResponse,
    MaskCoordinateMetadata,
    MultiLabelClassificationInferenceResponse,
    ObjectDetectionInferenceResponse,
    ObjectDetectionPrediction,
    Point,
    PointDC,
    SemanticSegmentationInferenceResponse,
    SemanticSegmentationPrediction,
)
from inference.core.env import (
    ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS,
    ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
    ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
    API_KEY,
    DISABLED_INFERENCE_MODELS_BACKENDS,
    GCP_SERVERLESS,
    MAX_ACTION_RECOGNITION_CANDIDATES,
    MAX_ACTION_RECOGNITION_RESPONSE_BYTES,
    MAX_VIDEO_DURATION_SECONDS,
    RFDETR_ONNX_MAX_RESOLUTION,
    TRIDETPLUS_ENABLED,
    VALID_INFERENCE_MODELS_BACKENDS,
    VJEPA2_1_ENABLED,
    WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT,
)
from inference.core.exceptions import (
    InvalidMaskDecodeArgument,
    ModelDeploymentNotSupportedError,
    PayloadTooLargeError,
    PostProcessingError,
)
from inference.core.models.action_recognition import merge_window_segments
from inference.core.models.base import Model
from inference.core.models.embeddings import make_embedding_info
from inference.core.models.semantic_segmentation_utils import (
    present_class_ids_from_label_map,
)
from inference.core.models.types import PreprocessReturnMetadata
from inference.core.roboflow_api import get_extra_weights_provider_headers
from inference.core.utils.action_recognition_results import (
    ActionRecognitionResultBudget,
)
from inference.core.utils.anomaly_map_encoding import encode_anomaly_map
from inference.core.utils.image_utils import load_image_bgr, load_image_rgb
from inference.core.utils.postprocess import bitpacked_masks2poly, mask2poly, masks2poly
from inference.core.utils.rle_to_polygon import rle_masks_to_polygons
from inference.core.utils.video_processing import VideoProcessingControl
from inference.core.utils.video_utils import (
    VideoDecodeState,
    probe_video,
    read_frame_windows,
    video_source_path,
)
from inference.core.utils.visualisation import draw_detection_predictions
from inference.core.workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)
from inference.models.aliases import resolve_roboflow_model_alias
from inference_models import (
    AutoModel,
    ClassificationModel,
    ClassificationPrediction,
    DepthEstimationModel,
    Detections,
    InstanceDetections,
    InstanceSegmentationModel,
    KeyPoints,
    KeyPointsDetectionModel,
    MultiLabelClassificationModel,
    MultiLabelClassificationPrediction,
    ObjectDetectionModel,
    PreProcessingOverrides,
    SemanticSegmentationModel,
)
from inference_models.configuration import (
    INFERENCE_MODELS_RFDETR_TRITON_POSTPROC_ENABLED,
    MAX_RFDETR_PIPELINE_DEPTH,
    get_rfdetr_pipeline_depth,
)
from inference_models.entities import ImageDimensions
from inference_models.models.base.action_recognition import (
    ActionRecognitionModel,
    effective_max_frame_side,
    plan_windows,
)
from inference_models.models.base.async_handoff import (
    STREAM_PIPELINE_CONTEXT_ID_KWARG,
    adapter_gpu_work_submitted,
    attach_adapter_mapped_kwargs,
    attach_async_response_future,
    get_adapter_gpu_submit_generation,
    get_adapter_mapped_kwargs,
    get_adapter_stream_pipeline_context_id,
    get_deferred_postprocess_done_event,
    get_deferred_postprocess_finalizer,
    mark_adapter_gpu_work_submitted,
)
from inference_models.models.base.instance_segmentation import InferenceFuture
from inference_models.models.base.semantic_segmentation import (
    SemanticSegmentationResult,
)
from inference_models.models.base.types import InstancesRLEMasks, PreprocessingMetadata
from inference_models.models.common.rle_utils import torch_mask_to_coco_rle
from inference_models.models.common.roboflow.post_processing import (
    ConfidenceFilter,
    resolve_mask_frame_size,
    scale_polygons_to_image,
)

DEFAULT_COLOR_PALETTE = [
    "#A351FB",
    "#FF4040",
    "#FFA1A0",
    "#FF7633",
    "#FFB633",
    "#D1D435",
    "#4CFB12",
    "#94CF1A",
    "#40DE8A",
    "#1B9640",
    "#00D6C1",
    "#2E9CAA",
    "#00C4FF",
    "#364797",
    "#6675FF",
    "#0019EF",
    "#863AFF",
    "#530087",
    "#CD3AFF",
    "#FF97CA",
    "#FF39C9",
]

_PINNED_HOST_BUFFER_CACHE_SIZE = 16
_PINNED_HOST_BUFFER_CONTEXT = local()


def get_pinned_buffer(name: str, shape, dtype: torch.dtype) -> torch.Tensor:
    """Return a thread-local pinned CPU scratch tensor for async DtoH copies.

    Response finalization can run on a worker thread while the inference thread
    submits later GPU work. Keeping this cache thread-local avoids two workers
    writing into the same scratch tensor. The small LRU cap prevents retaining a
    new pinned allocation for every transient shape.

    The cache is keyed by ``(name, dtype)`` only. When a cached buffer is large
    enough, this returns a **view** into that entry, not a fresh allocation.
    ``.numpy()`` and any slices alias the scratch memory until the next
    ``copy_`` into the same cache slot. Values that outlive the current
    finalization must be copied or reduced to scalars / fresh polygon arrays
    before returning.
    """
    cache = getattr(_PINNED_HOST_BUFFER_CONTEXT, "cache", None)
    if cache is None:
        cache = OrderedDict()
        _PINNED_HOST_BUFFER_CONTEXT.cache = cache
    key = (name, dtype)
    buf = cache.get(key)
    if buf is not None and all(buf.shape[i] >= shape[i] for i in range(len(shape))):
        cache.move_to_end(key)
        return buf[tuple(slice(0, s) for s in shape)]
    buf = torch.empty(shape, dtype=dtype, pin_memory=True)
    cache[key] = buf
    cache.move_to_end(key)
    while len(cache) > _PINNED_HOST_BUFFER_CACHE_SIZE:
        cache.popitem(last=False)
    return buf


def _resolve_response_future(
    future: Future,
    context: str,
):
    try:
        return future.result(timeout=WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT)
    except TimeoutError as error:
        raise RuntimeError(f"Timed out while waiting for {context}.") from error


class _PipelinePrimingSentinel:
    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debug only
        return "<_PIPELINE_PRIMING>"


_PIPELINE_PRIMING = _PipelinePrimingSentinel()


def _get_enabled_inference_models_backends() -> List[str]:
    """Return a stable backend request independent of Python hash seeding."""
    return sorted(
        VALID_INFERENCE_MODELS_BACKENDS.difference(DISABLED_INFERENCE_MODELS_BACKENDS)
    )


def _supports_independent_stage_execution(pre_process) -> bool:
    """Return whether preprocessing declares the composed-execution control."""
    try:
        parameters = signature(pre_process).parameters
    except (TypeError, ValueError):
        return False
    parameter = parameters.get("independent_stage_execution")
    return parameter is not None and parameter.kind in {
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    }


def _fixed_input_hw_from_backend(backend: Any) -> Optional[Tuple[int, int]]:
    """Return a fixed canvas from an inference-models backend, if it has one.

    Package backends (YOLO26 TRT and friends) keep the network size on
    ``_inference_config.network_input``. Packages that accept a per-call
    spatial size return ``None``.
    """
    network_input = getattr(
        getattr(backend, "_inference_config", None),
        "network_input",
        None,
    )
    if network_input is None:
        return None
    if getattr(network_input, "dynamic_spatial_size_supported", False):
        return None

    training_input_size = getattr(network_input, "training_input_size", None)
    try:
        height = int(getattr(training_input_size, "height", None))
        width = int(getattr(training_input_size, "width", None))
    except (TypeError, ValueError):
        return None
    if height <= 0 or width <= 0:
        return None

    return height, width


class InferenceModelsObjectDetectionAdapter(Model):
    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}

        self.api_key = api_key if api_key else API_KEY
        model_id = resolve_roboflow_model_alias(model_id=model_id)

        self.task_type = "object-detection"

        extra_weights_provider_headers = get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        backend = _get_enabled_inference_models_backends()
        self._model: ObjectDetectionModel = AutoModel.from_pretrained(
            model_id_or_path=model_id,
            api_key=self.api_key,
            allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
            allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
            weights_provider_extra_headers=extra_weights_provider_headers,
            backend=backend,
            rf_detr_max_input_resolution=RFDETR_ONNX_MAX_RESOLUTION,
            **kwargs,
        )
        fixed_input_hw = _fixed_input_hw_from_backend(self._model)
        if fixed_input_hw:
            self.img_size_h, self.img_size_w = fixed_input_hw
        self._preprocess_supports_independent_stage_execution = (
            _supports_independent_stage_execution(self._model.pre_process)
        )
        self.class_names = list(self._model.class_names)

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[Detections]:
        caller_color_format = kwargs.pop("input_color_format", None)
        kwargs = self.map_inference_kwargs(kwargs)
        kwargs["input_color_format"] = caller_color_format
        return self._model(images, **kwargs)

    def map_inference_kwargs(self, kwargs: dict) -> dict:
        kwargs["input_color_format"] = "bgr"
        pre_processing_overrides = PreProcessingOverrides(
            disable_contrast_enhancement=kwargs.get("disable_preproc_contrast", False),
            disable_grayscale=kwargs.get("disable_preproc_grayscale", False),
            disable_static_crop=kwargs.get("disable_preproc_static_crop", False),
        )
        kwargs["pre_processing_overrides"] = pre_processing_overrides
        return kwargs

    def preprocess(self, image: Any, **kwargs):
        is_batch = isinstance(image, list)
        images = image if is_batch else [image]
        np_images: List[np.ndarray] = [
            load_image_bgr(
                v,
                disable_preproc_auto_orient=kwargs.get(
                    "disable_preproc_auto_orient", False
                ),
            )
            for v in images
        ]
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        if self._preprocess_supports_independent_stage_execution:
            mapped_kwargs["independent_stage_execution"] = False
        return self._model.pre_process(np_images, **mapped_kwargs)

    def predict(self, img_in, **kwargs):
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        return self._model.forward(img_in, **mapped_kwargs)

    def postprocess(
        self,
        predictions: List[Detections],
        preprocess_return_metadata: PreprocessingMetadata,
        **kwargs,
    ) -> List[ObjectDetectionInferenceResponse]:
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        detections_list = self._model.post_process(
            predictions, preprocess_return_metadata, **mapped_kwargs
        )

        responses: List[ObjectDetectionInferenceResponse] = []
        for preproc_metadata, det in zip(preprocess_return_metadata, detections_list):
            H = preproc_metadata.original_size.height
            W = preproc_metadata.original_size.width

            xyxy = det.xyxy.detach().cpu().numpy()
            confs = det.confidence.detach().cpu().numpy()
            class_ids = det.class_id.detach().cpu().numpy()

            predictions: List[ObjectDetectionPrediction] = []

            for (x1, y1, x2, y2), conf, class_id in zip(xyxy, confs, class_ids):
                cx = (float(x1) + float(x2)) / 2.0
                cy = (float(y1) + float(y2)) / 2.0
                w = float(x2) - float(x1)
                h = float(y2) - float(y1)
                class_id_int = int(class_id)
                class_name = (
                    self.class_names[class_id_int]
                    if 0 <= class_id_int < len(self.class_names)
                    else str(class_id_int)
                )
                if (
                    kwargs.get("class_filter")
                    and class_name not in kwargs["class_filter"]
                ):
                    continue
                predictions.append(
                    ObjectDetectionPrediction(
                        x=cx,
                        y=cy,
                        width=w,
                        height=h,
                        confidence=float(conf),
                        **{"class": class_name},
                        class_id=class_id_int,
                    )
                )

            responses.append(
                ObjectDetectionInferenceResponse(
                    predictions=predictions,
                    image=InferenceResponseImage(width=W, height=H),
                )
            )
        return responses

    def clear_cache(self, delete_from_disk: bool = True) -> None:
        """Clears any cache if necessary. TODO: Implement this to delete the cache from the experimental model.

        Args:
            delete_from_disk (bool, optional): Whether to delete cached files from disk. Defaults to True.
        """
        pass

    def draw_predictions(
        self,
        inference_request: InferenceRequest,
        inference_response: InferenceResponse,
    ) -> bytes:
        """Draw predictions from an inference response onto the original image provided by an inference request

        Args:
            inference_request (ObjectDetectionInferenceRequest): The inference request containing the image on which to draw predictions
            inference_response (ObjectDetectionInferenceResponse): The inference response containing predictions to be drawn

        Returns:
            str: A base64 encoded image string
        """
        class_id_2_color = {
            i: DEFAULT_COLOR_PALETTE[i % len(DEFAULT_COLOR_PALETTE)]
            for i, class_name in enumerate(self._model.class_names)
        }
        return draw_detection_predictions(
            inference_request=inference_request,
            inference_response=inference_response,
            colors=class_id_2_color,
        )


_MASK_DECODE_MODE_TO_RESOLUTION_FACTOR = {
    "accurate": 1.0,
    "fast": 0.0,
}


def _resolve_masks_resolution_factor(
    *,
    mask_decode_mode: Optional[str],
    tradeoff_factor: Optional[float],
) -> float:
    """Collapse the request enum and factor onto one resolution factor.

    ``accurate`` keeps masks at image resolution and is the default, matching
    the published contract. ``fast`` leaves them on the model's own grid.
    ``tradeoff`` interpolates between the two by ``tradeoff_factor``.
    """
    if mask_decode_mode is None:
        return 1.0

    if mask_decode_mode in _MASK_DECODE_MODE_TO_RESOLUTION_FACTOR:
        return _MASK_DECODE_MODE_TO_RESOLUTION_FACTOR[mask_decode_mode]

    if mask_decode_mode != "tradeoff":
        raise InvalidMaskDecodeArgument(
            f"Invalid mask_decode_mode: {mask_decode_mode}. "
            "Must be one of ['accurate', 'fast', 'tradeoff']"
        )

    resolution_factor = 0.0 if tradeoff_factor is None else float(tradeoff_factor)
    if not 0.0 <= resolution_factor <= 1.0:
        raise InvalidMaskDecodeArgument(
            f"Invalid tradeoff_factor: {resolution_factor}. Must be in [0.0, 1.0]"
        )

    return resolution_factor


class InferenceModelsInstanceSegmentationAdapter(Model):
    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}

        self.api_key = api_key if api_key else API_KEY
        model_id = resolve_roboflow_model_alias(model_id=model_id)

        self.task_type = "instance-segmentation"

        extra_weights_provider_headers = get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        backend = _get_enabled_inference_models_backends()
        self._model: InstanceSegmentationModel = AutoModel.from_pretrained(
            model_id_or_path=model_id,
            api_key=self.api_key,
            allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
            allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
            weights_provider_extra_headers=extra_weights_provider_headers,
            backend=backend,
            rf_detr_max_input_resolution=RFDETR_ONNX_MAX_RESOLUTION,
            **kwargs,
        )
        fixed_input_hw = _fixed_input_hw_from_backend(self._model)
        if fixed_input_hw:
            self.img_size_h, self.img_size_w = fixed_input_hw
        self.class_names = list(self._model.class_names)
        # Stream pipelining: depth=1 means original synchronous behavior
        # (preprocess→forward→postprocess on each frame, in order). depth=2
        # means two stages in parallel: while the GPU works on the current
        # frame, the CPU prepares/submits the next frame, then harvests the
        # previous response. Only models that explicitly support the deferred
        # GPU handoff contract can use this; other instance-segmentation
        # backends keep depth=1 even if RFDETR_PIPELINE_DEPTH is set.
        self._pipeline_depth = self._resolve_pipeline_depth()
        self._response_delay = max(1, self._pipeline_depth - 1)
        # Per-adapter in-flight futures + metadata. Not thread-safe; the
        # InferencePipeline is single-producer and the adapter is owned by a
        # single worker.
        self._pending_gpu_submissions: Deque[
            Tuple[InferenceFuture, PreprocessingMetadata, dict]
        ] = deque()
        self._pending_futures: Deque[
            Tuple[InferenceFuture, PreprocessingMetadata, dict]
        ] = deque()
        self._gpu_submit_generation = 0
        self._response_executor: Optional[ThreadPoolExecutor] = None
        self._response_executor_finalizer = None
        self._response_futures: Deque[
            Tuple[
                Future[List[InstanceSegmentationInferenceResponse]],
                Optional[str],
            ]
        ] = deque()

    def _resolve_pipeline_depth(self) -> int:
        requested_depth = min(get_rfdetr_pipeline_depth(), MAX_RFDETR_PIPELINE_DEPTH)
        if requested_depth <= 1 or self._model_supports_stream_pipeline():
            return requested_depth
        return 1

    def _model_supports_stream_pipeline(self) -> bool:
        supports_stream_pipeline = getattr(
            self._model, "supports_stream_pipeline", False
        )
        if callable(supports_stream_pipeline):
            return bool(supports_stream_pipeline())
        return bool(supports_stream_pipeline)

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[InstanceDetections]:
        enforce_dense_masks = (
            False
            if GCP_SERVERLESS
            else kwargs.get("enforce_dense_masks_in_inference_models", False)
        )
        if not enforce_dense_masks and "rle" not in self._model.supported_mask_formats:
            raise PostProcessingError(
                "RLE masks are required on the tensor-native instance-segmentation "
                "path (enforce_dense_masks_in_inference_models is False) but the loaded "
                f"model only supports mask formats {self._model.supported_mask_formats}. "
                "Either use a model that supports 'rle' or set "
                "enforce_dense_masks_in_inference_models=True to receive dense masks."
            )
        caller_color_format = kwargs.pop("input_color_format", None)
        kwargs = self.map_inference_kwargs(kwargs)
        kwargs["input_color_format"] = caller_color_format
        return self._model(images, **kwargs)

    def map_inference_kwargs(self, kwargs: dict) -> dict:
        kwargs["input_color_format"] = "bgr"
        allow_reduced_masks = kwargs.pop("allow_reduced_mask_resolution", False)
        resolution_factor = _resolve_masks_resolution_factor(
            mask_decode_mode=kwargs.pop("mask_decode_mode", None),
            tradeoff_factor=kwargs.pop("tradeoff_factor", None),
        )
        kwargs["masks_resolution_factor"] = (
            resolution_factor if allow_reduced_masks else 1.0
        )
        pre_processing_overrides = PreProcessingOverrides(
            disable_contrast_enhancement=kwargs.get("disable_preproc_contrast", False),
            disable_grayscale=kwargs.get("disable_preproc_grayscale", False),
            disable_static_crop=kwargs.get("disable_preproc_static_crop", False),
        )
        if GCP_SERVERLESS:
            enforce_dense_masks_in_inference_models = False
        else:
            enforce_dense_masks_in_inference_models = kwargs.get(
                "enforce_dense_masks_in_inference_models",
                False,
            )
        # Consumed here — must not leak into the model call, whose deeper
        # pre/post stages do not accept arbitrary kwargs.
        kwargs.pop("enforce_dense_masks_in_inference_models", None)
        kwargs["pre_processing_overrides"] = pre_processing_overrides
        if (
            "rle" in self._model.supported_mask_formats
            and not enforce_dense_masks_in_inference_models
        ):
            kwargs["mask_format"] = "rle"
        kwargs.pop(STREAM_PIPELINE_CONTEXT_ID_KWARG, None)
        return kwargs

    def preprocess(self, image: Any, **kwargs):
        is_batch = isinstance(image, list)
        images = image if is_batch else [image]
        np_images: List[np.ndarray] = [
            load_image_bgr(
                v,
                disable_preproc_auto_orient=kwargs.get(
                    "disable_preproc_auto_orient", False
                ),
            )
            for v in images
        ]
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        return self._model.pre_process(np_images, **mapped_kwargs)

    def _request_batch_size(self, img_in: Any) -> int:
        pre_processing_meta = getattr(img_in, "_pre_processing_meta", None)
        if isinstance(pre_processing_meta, (list, tuple)):
            return len(pre_processing_meta)
        shape = getattr(img_in, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
        if isinstance(img_in, (list, tuple)):
            return len(img_in)
        return 1

    def predict(self, img_in, **kwargs):
        allow_reduced_masks = kwargs.get("allow_reduced_mask_resolution", False)
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        if self._pipeline_depth <= 1:
            # Original path: forward on current frame, postprocess on
            # current frame, all synchronous.
            return self._model.forward(img_in, **mapped_kwargs)
        if self._request_batch_size(img_in) > 1:
            return self._model.forward(img_in, **mapped_kwargs)

        mapped_kwargs["defer_count_to_adapter"] = (
            kwargs.get("response_mask_format") != "rle"
        )
        mapped_kwargs["defer_postprocess_sync"] = True
        mapped_kwargs["reuse_trt_graph_outputs"] = True
        # Pipelined path: before launching frame N's forward, enqueue the
        # oldest frame whose postprocess metadata is already known. That keeps
        # postprocess off the current frame's postprocess() host path while
        # still preserving the correctness dependency for reused TRT outputs.
        self._submit_next_pending_gpu_work()
        pre_processing_meta = getattr(img_in, "_pre_processing_meta", None)
        fut = self._model.forward_async(img_in, pre_processing_meta, **mapped_kwargs)
        fut._adapter_allow_reduced_mask_resolution = allow_reduced_masks
        stream_pipeline_context_id = kwargs.get(STREAM_PIPELINE_CONTEXT_ID_KWARG)
        if not isinstance(stream_pipeline_context_id, str):
            stream_pipeline_context_id = None
        attach_adapter_mapped_kwargs(
            fut,
            mapped_kwargs,
            stream_pipeline_context_id=stream_pipeline_context_id,
        )
        if pre_processing_meta is not None:
            self._submit_future_gpu_work(fut, pre_processing_meta, mapped_kwargs)
        self._submit_ready_responses()
        return fut

    def flush(self) -> List[InstanceSegmentationInferenceResponse]:
        """Drain the tail of the pipelined queue.

        Returns responses for any in-flight frames whose forward/postprocess
        GPU work was submitted but whose CPU-visible response has not yet been
        materialized. Callers that use `RFDETR_PIPELINE_DEPTH>=2` MUST invoke
        this at stream end or the final frames will be dropped.
        """
        if self._pipeline_depth <= 1:
            return []
        self._submit_all_pending_gpu_work()
        self._submit_all_pending_responses()
        responses: List[InstanceSegmentationInferenceResponse] = []
        while self._response_futures:
            response_future, _ = self._response_futures.popleft()
            responses.extend(
                _resolve_response_future(
                    future=response_future,
                    context="RF-DETR stream pipeline flush",
                )
            )
        return responses

    def shutdown_pipeline(self) -> None:
        if self._response_executor is None:
            return None
        finalizer = self._response_executor_finalizer
        if finalizer is not None and finalizer.alive:
            finalizer.detach()
        self._response_executor.shutdown(wait=False)
        self._response_executor = None
        self._response_executor_finalizer = None

    def _get_response_executor(self) -> ThreadPoolExecutor:
        if self._response_executor is None:
            self._response_executor = ThreadPoolExecutor(max_workers=1)
            self._response_executor_finalizer = finalize(
                self,
                self._response_executor.shutdown,
                wait=False,
            )
        return self._response_executor

    def _submit_future_gpu_work(
        self,
        fut: InferenceFuture,
        meta: PreprocessingMetadata,
        mapped_kwargs: dict,
    ) -> None:
        if adapter_gpu_work_submitted(fut):
            return None
        fut._meta = meta  # type: ignore[attr-defined]
        fut._kwargs = mapped_kwargs  # type: ignore[attr-defined]
        submit_gpu_work = getattr(fut, "submit_gpu_work", None)
        if callable(submit_gpu_work):
            submit_gpu_work(meta)
            self._gpu_submit_generation = getattr(self, "_gpu_submit_generation", 0) + 1
            mark_adapter_gpu_work_submitted(fut, self._gpu_submit_generation)

    def _submit_next_pending_gpu_work(self) -> None:
        if not self._pending_gpu_submissions:
            return None
        self._submit_future_gpu_work(*self._pending_gpu_submissions.popleft())

    def _submit_all_pending_gpu_work(self) -> None:
        while self._pending_gpu_submissions:
            self._submit_future_gpu_work(*self._pending_gpu_submissions.popleft())

    def _submit_response_build(
        self,
        fut: InferenceFuture,
        meta: PreprocessingMetadata,
        mapped_kwargs: dict,
    ) -> None:
        fut._meta = meta  # type: ignore[attr-defined]
        fut._kwargs = mapped_kwargs  # type: ignore[attr-defined]
        response_future = self._get_response_executor().submit(
            self._finalize_future,
            fut,
            meta,
            mapped_kwargs,
        )
        context_id = get_adapter_stream_pipeline_context_id(fut)
        self._response_futures.append(
            (
                response_future,
                context_id,
            )
        )

    def _submit_ready_responses(self) -> None:
        while self._pending_futures:
            fut, meta, mapped_kwargs = self._pending_futures[0]
            submit_generation = get_adapter_gpu_submit_generation(fut)
            if submit_generation is None:
                self._submit_future_gpu_work(fut, meta, mapped_kwargs)
                submit_generation = get_adapter_gpu_submit_generation(fut)
            if submit_generation is None:
                break
            gpu_submit_generation = getattr(self, "_gpu_submit_generation", 0)
            if gpu_submit_generation < submit_generation + self._response_delay:
                break
            self._submit_response_build(*self._pending_futures.popleft())

    def _submit_all_pending_responses(self) -> None:
        while self._pending_futures:
            self._submit_response_build(*self._pending_futures.popleft())

    def postprocess(
        self,
        predictions,
        preprocess_return_metadata: PreprocessingMetadata,
        **kwargs,
    ) -> List[InstanceSegmentationInferenceResponse]:
        if self._pipeline_depth <= 1 or not isinstance(predictions, InferenceFuture):
            return self._postprocess_sync(
                predictions, preprocess_return_metadata, **kwargs
            )
        fut: InferenceFuture = predictions
        mapped_kwargs = get_adapter_mapped_kwargs(fut)
        self._pending_gpu_submissions.append(
            (
                fut,
                preprocess_return_metadata,
                mapped_kwargs,
            )
        )
        self._pending_futures.append((fut, preprocess_return_metadata, mapped_kwargs))
        if len(self._pending_futures) > self._response_delay:
            self._submit_next_pending_gpu_work()
            self._submit_ready_responses()

        if not self._response_futures:
            return self._empty_responses_for_metadata(
                preprocess_return_metadata=preprocess_return_metadata,
                workflow_execution=kwargs.get("source") == "workflow-execution",
            )

        response_future, context_id = self._response_futures.popleft()
        if kwargs.get("source") == "workflow-execution":
            responses = self._empty_responses_for_metadata(
                preprocess_return_metadata=preprocess_return_metadata,
                workflow_execution=True,
            )
            if responses:
                attach_async_response_future(
                    response=responses[0],
                    response_future=response_future,
                    context_id=context_id,
                )
            return responses
        return _resolve_response_future(
            future=response_future,
            context="RF-DETR stream pipeline response finalization",
        )

    def _empty_responses_for_metadata(
        self,
        preprocess_return_metadata: PreprocessingMetadata,
        workflow_execution: bool,
    ) -> List[InstanceSegmentationInferenceResponse]:
        if workflow_execution:
            return [
                InstanceSegmentationInferenceResponseDC(
                    predictions=[],
                    image=InferenceResponseImageDC(
                        width=m.original_size.width,
                        height=m.original_size.height,
                    ),
                )
                for m in preprocess_return_metadata
            ]
        return [
            InstanceSegmentationInferenceResponse(
                predictions=[],
                image=InferenceResponseImage(
                    width=m.original_size.width,
                    height=m.original_size.height,
                ),
            )
            for m in preprocess_return_metadata
        ]

    def _finalize_future(
        self,
        fut: InferenceFuture,
        preprocess_return_metadata: PreprocessingMetadata,
        mapped_kwargs: dict,
    ) -> List[InstanceSegmentationInferenceResponse]:
        # Override the future's stashed meta (which was `None` at submit
        # time) with the correct metadata for the frame whose forward pass
        # the future represents. This is an allowed private-surface tweak
        # because _DirectInferenceFuture's post_process is memoised.
        fut._meta = preprocess_return_metadata  # type: ignore[attr-defined]
        fut._kwargs = mapped_kwargs  # type: ignore[attr-defined]
        detections_list = fut.result()
        response_kwargs = dict(mapped_kwargs)
        response_kwargs["allow_reduced_mask_resolution"] = getattr(
            fut, "_adapter_allow_reduced_mask_resolution", False
        )
        return self._build_responses_from_detections(
            detections_list, preprocess_return_metadata, **response_kwargs
        )

    def _postprocess_sync(
        self,
        predictions: List[InstanceDetections],
        preprocess_return_metadata: PreprocessingMetadata,
        **kwargs,
    ) -> List[InstanceSegmentationInferenceResponse]:
        return_in_rle = kwargs.get("response_mask_format") == "rle"
        allow_reduced_masks = kwargs.get("allow_reduced_mask_resolution", False)
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        mapped_kwargs["defer_count_to_adapter"] = not return_in_rle
        detections_list = self._model.post_process(
            predictions, preprocess_return_metadata, **mapped_kwargs
        )
        return self._build_responses_from_detections(
            detections_list,
            preprocess_return_metadata,
            allow_reduced_mask_resolution=allow_reduced_masks,
            **kwargs,
        )

    def _build_responses_from_detections(
        self,
        detections_list: List[InstanceDetections],
        preprocess_return_metadata: PreprocessingMetadata,
        **kwargs,
    ) -> List[InstanceSegmentationInferenceResponse]:
        return_in_rle = kwargs.get("response_mask_format") == "rle"
        # Workflow callers consume a plain dict via `_is_response_dc_to_dict`;
        # dataclasses avoid pydantic validation + `model_dump` overhead per
        # frame. Keep the pydantic path for RLE responses and for non-workflow
        # callers that rely on the response model type.
        use_dc = (
            kwargs.get("source") == "workflow-execution"
            and not return_in_rle
            and getattr(self, "_pipeline_depth", 1) > 1
        )

        responses: List[InstanceSegmentationInferenceResponse] = []
        for preproc_metadata, det in zip(preprocess_return_metadata, detections_list):
            finalize_pending = get_deferred_postprocess_finalizer(det)
            if callable(finalize_pending):
                det = finalize_pending()
            H = preproc_metadata.original_size.height
            W = preproc_metadata.original_size.width

            combined_gpu = getattr(det, "_combined_gpu", None)
            mask_gpu = getattr(det, "_mask_gpu", None)
            mask_packed_gpu = getattr(det, "_mask_packed_gpu", None)
            mask_cpu = getattr(det, "_mask_cpu", None)
            defer_count_to_adapter = getattr(det, "_defer_count_to_adapter", False)
            done_event = get_deferred_postprocess_done_event(det)
            dense_mask_cuda = isinstance(mask_gpu, torch.Tensor) and mask_gpu.is_cuda
            packed_mask_cuda = (
                isinstance(mask_packed_gpu, torch.Tensor) and mask_packed_gpu.is_cuda
            )
            if (
                not return_in_rle
                and done_event is not None
                and (dense_mask_cuda or packed_mask_cuda)
            ):
                device = mask_gpu.device if dense_mask_cuda else mask_packed_gpu.device
                stream = torch.cuda.current_stream(device)
                done_event.wait(stream)

                if (
                    defer_count_to_adapter
                    and isinstance(combined_gpu, torch.Tensor)
                    and combined_gpu.is_cuda
                ):
                    # combined_np / class_column / combined_slice are scratch views;
                    # use only for survivor counting and in-loop scalar extraction.
                    combined_host = get_pinned_buffer(
                        "combined_full",
                        tuple(combined_gpu.shape),
                        combined_gpu.dtype,
                    )
                    combined_host.copy_(combined_gpu, non_blocking=True)
                    stream.synchronize()
                    combined_np = combined_host.numpy()
                    class_column = combined_np[:, 5]
                    inactive_indices = np.flatnonzero(class_column < 0)
                    n_survivors = (
                        int(inactive_indices[0])
                        if inactive_indices.size > 0
                        else int(class_column.shape[0])
                    )
                    if n_survivors == 0:
                        xyxy = np.empty((0, 4), dtype=np.int32)
                        confs = np.empty((0,), dtype=np.float32)
                        class_ids = np.empty((0,), dtype=np.int32)
                        polys_or_rles = []
                    else:
                        combined_slice = combined_np[:n_survivors]
                        xyxy = combined_slice[:, :4]
                        confs = combined_slice[:, 4].view(np.float32)
                        class_ids = combined_slice[:, 5]
                        if packed_mask_cuda:
                            packed_slice = mask_packed_gpu[:n_survivors]
                            packed_host = get_pinned_buffer(
                                "mask_packed",
                                tuple(packed_slice.shape),
                                packed_slice.dtype,
                            )
                            packed_host.copy_(packed_slice, non_blocking=True)
                            stream.synchronize()
                            polys_or_rles = bitpacked_masks2poly(
                                packed_host.numpy(), width=W
                            )
                        else:
                            mask_slice = mask_gpu[:n_survivors]
                            mask_host = get_pinned_buffer(
                                "mask", tuple(mask_slice.shape), mask_slice.dtype
                            )
                            mask_host.copy_(mask_slice, non_blocking=True)
                            stream.synchronize()
                            polys_or_rles = masks2poly(mask_host.numpy())
                else:
                    n_survivors = int(det.xyxy.shape[0])
                    if n_survivors == 0:
                        xyxy = np.empty((0, 4), dtype=np.int32)
                        confs = np.empty((0,), dtype=np.float32)
                        class_ids = np.empty((0,), dtype=np.int32)
                        polys_or_rles = []
                    else:
                        mask_slice = mask_gpu[:n_survivors]
                        mask_host = get_pinned_buffer(
                            "mask", tuple(mask_slice.shape), mask_slice.dtype
                        )
                        if (
                            isinstance(combined_gpu, torch.Tensor)
                            and combined_gpu.is_cuda
                            and tuple(combined_gpu.shape)
                            == (n_survivors, det.xyxy.shape[1] + 2)
                        ):
                            combined_slice = combined_gpu[:n_survivors]
                            combined_host = get_pinned_buffer(
                                "combined",
                                tuple(combined_slice.shape),
                                combined_slice.dtype,
                            )
                            combined_host.copy_(combined_slice, non_blocking=True)
                            mask_host.copy_(mask_slice, non_blocking=True)
                            stream.synchronize()
                            combined_np = combined_host.numpy()
                            xyxy = combined_np[:, :4]
                            confs = combined_np[:, 4].view(np.float32)
                            class_ids = combined_np[:, 5]
                            polys_or_rles = masks2poly(mask_host.numpy())
                        else:
                            xyxy_host = get_pinned_buffer(
                                "xyxy", tuple(det.xyxy.shape), det.xyxy.dtype
                            )
                            conf_host = get_pinned_buffer(
                                "conf",
                                tuple(det.confidence.shape),
                                det.confidence.dtype,
                            )
                            class_host = get_pinned_buffer(
                                "class_id",
                                tuple(det.class_id.shape),
                                det.class_id.dtype,
                            )
                            xyxy_host.copy_(det.xyxy, non_blocking=True)
                            conf_host.copy_(det.confidence, non_blocking=True)
                            class_host.copy_(det.class_id, non_blocking=True)
                            mask_host.copy_(mask_slice, non_blocking=True)
                            stream.synchronize()
                            xyxy = xyxy_host.numpy()
                            confs = conf_host.numpy()
                            class_ids = class_host.numpy()
                            polys_or_rles = masks2poly(mask_host.numpy())
            elif not return_in_rle and isinstance(mask_cpu, np.ndarray):
                xyxy = det.xyxy.detach().cpu().numpy()
                confs = det.confidence.detach().cpu().numpy()
                class_ids = det.class_id.detach().cpu().numpy()
                polys_or_rles = masks2poly(mask_cpu)
            else:
                xyxy = det.xyxy.detach().cpu().numpy()
                confs = det.confidence.detach().cpu().numpy()
                if isinstance(det.mask, torch.Tensor):
                    masks = det.mask.detach().cpu()
                    if return_in_rle:
                        polys_or_rles = [
                            torch_mask_to_coco_rle(mask=mask) for mask in masks
                        ]
                    else:
                        polys_or_rles = masks2poly(masks.numpy())
                else:
                    if return_in_rle:
                        polys_or_rles = det.mask.to_coco_rle_masks()
                    else:
                        polys_or_rles = rle_masks2poly(det.mask)
                class_ids = det.class_id.detach().cpu().numpy()

            # Some branches above intentionally keep numpy views into
            # thread-local pinned scratch buffers. Only scalar values and
            # polygon/RLE lists may be stored on responses below; do not return
            # those arrays or any view derived from them.
            mask_size = getattr(det, "mask_size", None)
            produced_against = resolve_mask_frame_size(preproc_metadata)
            different_grid = mask_size is not None and tuple(mask_size) != (H, W)
            # Async responses receive the already-resolved model factor.
            native_grid = kwargs.get("allow_reduced_mask_resolution", False) or (
                kwargs.get("masks_resolution_factor", 1.0) != 1.0
            )
            mask_metadata = None
            original_image = None
            output_height, output_width = H, W
            box_scale_x = box_scale_y = 1.0
            if native_grid and mask_size is not None:
                output_height, output_width = int(mask_size[0]), int(mask_size[1])
                original_image = InferenceResponseImage(width=W, height=H)
                mask_metadata = MaskCoordinateMetadata(
                    height=int(mask_size[0]),
                    width=int(mask_size[1]),
                    scale_x=W / mask_size[1],
                    scale_y=H / mask_size[0],
                )
            if different_grid and not native_grid:
                box_scale_x = produced_against.width / mask_size[1]
                box_scale_y = produced_against.height / mask_size[0]
            if not return_in_rle and different_grid and not native_grid:
                polys_or_rles = scale_polygons_to_image(
                    polys_or_rles,
                    mask_size=ImageDimensions(
                        height=int(mask_size[0]), width=int(mask_size[1])
                    ),
                    image_size=produced_against,
                )

            predictions: List[
                Union[InstanceSegmentationPrediction, InstanceSegmentationRLEPrediction]
            ] = []

            for (x1, y1, x2, y2), mask_as_poly_or_rle, conf, class_id in zip(
                xyxy, polys_or_rles, confs, class_ids
            ):
                cx = (float(x1) + float(x2)) / 2.0 * box_scale_x
                cy = (float(y1) + float(y2)) / 2.0 * box_scale_y
                w = (float(x2) - float(x1)) * box_scale_x
                h = (float(y2) - float(y1)) * box_scale_y
                class_id_int = int(class_id)
                class_name = (
                    self.class_names[class_id_int]
                    if 0 <= class_id_int < len(self.class_names)
                    else str(class_id_int)
                )
                if (
                    kwargs.get("class_filter")
                    and class_name not in kwargs["class_filter"]
                ):
                    continue
                if use_dc:
                    predictions.append(
                        InstanceSegmentationPredictionDC(
                            x=cx,
                            y=cy,
                            width=w,
                            height=h,
                            confidence=float(conf),
                            class_name=class_name,
                            class_id=class_id_int,
                            points=[
                                PointDC(x=float(point[0]), y=float(point[1]))
                                for point in mask_as_poly_or_rle
                            ],
                        )
                    )
                else:
                    if not return_in_rle:
                        predictions.append(
                            InstanceSegmentationPrediction(
                                x=cx,
                                y=cy,
                                width=w,
                                height=h,
                                confidence=float(conf),
                                points=[
                                    Point(x=point[0], y=point[1])
                                    for point in mask_as_poly_or_rle
                                ],
                                **{"class": class_name},
                                class_id=class_id_int,
                            )
                        )
                    else:
                        if isinstance(mask_as_poly_or_rle["counts"], bytes):
                            mask_as_poly_or_rle["counts"] = mask_as_poly_or_rle[
                                "counts"
                            ].decode("ascii")
                        predictions.append(
                            InstanceSegmentationRLEPrediction(
                                x=cx,
                                y=cy,
                                width=w,
                                height=h,
                                confidence=float(conf),
                                rle=mask_as_poly_or_rle,
                                **{"class": class_name},
                                class_id=class_id_int,
                            )
                        )

            if use_dc:
                responses.append(
                    InstanceSegmentationInferenceResponseDC(
                        predictions=predictions,
                        image=InferenceResponseImageDC(
                            width=output_width, height=output_height
                        ),
                        original_image=original_image,
                        mask_metadata=mask_metadata,
                    )
                )
            else:
                responses.append(
                    InstanceSegmentationInferenceResponse(
                        predictions=predictions,
                        image=InferenceResponseImage(
                            width=output_width, height=output_height
                        ),
                        original_image=original_image,
                        mask_metadata=mask_metadata,
                    )
                )
        return responses

    def clear_cache(self, delete_from_disk: bool = True) -> None:
        """Clears any cache if necessary. TODO: Implement this to delete the cache from the experimental model.

        Args:
            delete_from_disk (bool, optional): Whether to delete cached files from disk. Defaults to True.
        """
        pass

    def draw_predictions(
        self,
        inference_request: InferenceRequest,
        inference_response: InferenceResponse,
    ) -> bytes:
        """Draw predictions from an inference response onto the original image provided by an inference request

        Args:
            inference_request (ObjectDetectionInferenceRequest): The inference request containing the image on which to draw predictions
            inference_response (ObjectDetectionInferenceResponse): The inference response containing predictions to be drawn

        Returns:
            str: A base64 encoded image string
        """
        class_id_2_color = {
            i: DEFAULT_COLOR_PALETTE[i % len(DEFAULT_COLOR_PALETTE)]
            for i, class_name in enumerate(self._model.class_names)
        }
        return draw_detection_predictions(
            inference_request=inference_request,
            inference_response=inference_response,
            colors=class_id_2_color,
        )


def rle_masks2poly(masks: InstancesRLEMasks) -> List[np.ndarray]:
    if INFERENCE_MODELS_RFDETR_TRITON_POSTPROC_ENABLED:
        return rle_masks_to_polygons(masks=masks)

    segments = []
    # counts are encoded on the mask grid, which is not the image grid once a
    # resolution factor below 1.0 is in play. Decoding on image_size makes
    # pycocotools reinterpret the runs without error and yields garbage.
    h, w = masks.mask_size or masks.image_size
    for counts in masks.masks:
        rle_dict = {"size": [h, w], "counts": counts}
        decoded_rle = np.ascontiguousarray(mask_utils.decode(rle_dict))
        if not np.any(decoded_rle):
            segments.append(np.zeros((0, 2), dtype=np.float32))
            continue
        segments.append(mask2poly(decoded_rle))
    return segments


class InferenceModelsKeyPointsDetectionAdapter(Model):
    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}

        self.api_key = api_key if api_key else API_KEY
        model_id = resolve_roboflow_model_alias(model_id=model_id)

        self.task_type = "keypoint-detection"

        extra_weights_provider_headers = get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        backend = _get_enabled_inference_models_backends()
        self._model: KeyPointsDetectionModel = AutoModel.from_pretrained(
            model_id_or_path=model_id,
            api_key=self.api_key,
            allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
            allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
            weights_provider_extra_headers=extra_weights_provider_headers,
            backend=backend,
            **kwargs,
        )
        fixed_input_hw = _fixed_input_hw_from_backend(self._model)
        if fixed_input_hw:
            self.img_size_h, self.img_size_w = fixed_input_hw
        self.class_names = list(self._model.class_names)
        self.key_points_classes = list(self._model.key_points_classes)

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> Tuple[List[KeyPoints], Optional[List[Detections]]]:
        caller_color_format = kwargs.pop("input_color_format", None)
        kwargs = self.map_inference_kwargs(kwargs)
        kwargs["input_color_format"] = caller_color_format
        return self._model(images, **kwargs)

    def map_inference_kwargs(self, kwargs: dict) -> dict:
        kwargs["input_color_format"] = "bgr"
        if "request" in kwargs:
            keypoint_confidence_threshold = kwargs["request"].keypoint_confidence
            kwargs["key_points_threshold"] = keypoint_confidence_threshold
        pre_processing_overrides = PreProcessingOverrides(
            disable_contrast_enhancement=kwargs.get("disable_preproc_contrast", False),
            disable_grayscale=kwargs.get("disable_preproc_grayscale", False),
            disable_static_crop=kwargs.get("disable_preproc_static_crop", False),
        )
        kwargs["pre_processing_overrides"] = pre_processing_overrides
        return kwargs

    def preprocess(self, image: Any, **kwargs):
        is_batch = isinstance(image, list)
        images = image if is_batch else [image]
        np_images: List[np.ndarray] = [
            load_image_bgr(
                v,
                disable_preproc_auto_orient=kwargs.get(
                    "disable_preproc_auto_orient", False
                ),
            )
            for v in images
        ]
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        return self._model.pre_process(np_images, **mapped_kwargs)

    def predict(self, img_in, **kwargs):
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        return self._model.forward(img_in, **mapped_kwargs)

    def postprocess(
        self,
        predictions: Tuple[List[KeyPoints], Optional[List[Detections]]],
        preprocess_return_metadata: PreprocessingMetadata,
        **kwargs,
    ) -> List[KeypointsDetectionInferenceResponse]:
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        keypoints_list, detections_list = self._model.post_process(
            predictions, preprocess_return_metadata, **mapped_kwargs
        )
        if detections_list is None:
            raise RuntimeError(
                "Keypoints detection model does not provide instances detection - this is not supported for "
                "models from `inference-models` package which are adapted to work with `inference`."
            )
        key_points_classes = self._model.key_points_classes
        responses: List[KeypointsDetectionInferenceResponse] = []
        for preproc_metadata, keypoints, det in zip(
            preprocess_return_metadata, keypoints_list, detections_list
        ):

            H = preproc_metadata.original_size.height
            W = preproc_metadata.original_size.width

            xyxy = det.xyxy.detach().cpu().numpy()
            confs = det.confidence.detach().cpu().numpy()
            class_ids = det.class_id.detach().cpu().numpy()
            keypoints_xy = keypoints.xy.detach().cpu().tolist()
            keypoints_class_id = keypoints.class_id.detach().cpu().tolist()
            keypoints_confidence = keypoints.confidence.detach().cpu().tolist()
            predictions: List[KeypointsPrediction] = []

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
                cx = (float(x1) + float(x2)) / 2.0
                cy = (float(y1) + float(y2)) / 2.0
                w = float(x2) - float(x1)
                h = float(y2) - float(y1)
                class_id_int = int(class_id)
                class_name = (
                    self.class_names[class_id_int]
                    if 0 <= class_id_int < len(self.class_names)
                    else str(class_id_int)
                )
                if (
                    kwargs.get("class_filter")
                    and class_name not in kwargs["class_filter"]
                ):
                    continue
                predictions.append(
                    KeypointsPrediction(
                        x=cx,
                        y=cy,
                        width=w,
                        height=h,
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
                    predictions=predictions,
                    image=InferenceResponseImage(width=W, height=H),
                )
            )

        return responses

    def clear_cache(self, delete_from_disk: bool = True) -> None:
        """Clears any cache if necessary. TODO: Implement this to delete the cache from the experimental model.

        Args:
            delete_from_disk (bool, optional): Whether to delete cached files from disk. Defaults to True.
        """
        pass

    def draw_predictions(
        self,
        inference_request: InferenceRequest,
        inference_response: InferenceResponse,
    ) -> bytes:
        """Draw predictions from an inference response onto the original image provided by an inference request

        Args:
            inference_request (ObjectDetectionInferenceRequest): The inference request containing the image on which to draw predictions
            inference_response (ObjectDetectionInferenceResponse): The inference response containing predictions to be drawn

        Returns:
            str: A base64 encoded image string
        """
        class_id_2_color = {
            i: DEFAULT_COLOR_PALETTE[i % len(DEFAULT_COLOR_PALETTE)]
            for i, class_name in enumerate(self._model.class_names)
        }
        return draw_detection_predictions(
            inference_request=inference_request,
            inference_response=inference_response,
            colors=class_id_2_color,
        )


def model_keypoints_to_response(
    instance_keypoints_xy: List[
        List[Union[float, int]]
    ],  # (num_key_points_foc_class_of_object, 2)
    instance_keypoints_confidence: List[float],  # (instance_key_points, )
    instance_keypoints_class_id: int,
    key_points_classes: List[List[str]],
) -> List[Keypoint]:
    keypoint_classes = key_points_classes[instance_keypoints_class_id]
    results = []
    for keypoint_class_id, ((x, y), confidence, keypoint_class_name) in enumerate(
        zip(instance_keypoints_xy, instance_keypoints_confidence, keypoint_classes)
    ):
        if confidence <= 0.0:
            continue
        keypoint = Keypoint(
            x=x,
            y=y,
            confidence=confidence,
            class_id=keypoint_class_id,
            **{"class": keypoint_class_name},
        )
        results.append(keypoint)
    return results


class InferenceModelsClassificationAdapter(Model):
    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}

        self.api_key = api_key if api_key else API_KEY
        model_id = resolve_roboflow_model_alias(model_id=model_id)
        self._embedding_model_id = model_id

        self.task_type = "classification"
        extra_weights_provider_headers = get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        backend = _get_enabled_inference_models_backends()
        self._model: Union[ClassificationModel, MultiLabelClassificationModel] = (
            AutoModel.from_pretrained(
                model_id_or_path=model_id,
                api_key=self.api_key,
                allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
                allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
                weights_provider_extra_headers=extra_weights_provider_headers,
                backend=backend,
                **kwargs,
            )
        )
        fixed_input_hw = _fixed_input_hw_from_backend(self._model)
        if fixed_input_hw:
            self.img_size_h, self.img_size_w = fixed_input_hw
        self.class_names = list(self._model.class_names)

    def infer_embeddings_from_request(self, request):
        """Generate embeddings and serialize them at the HTTP response boundary.

        Args:
            request: Input images, output type and preprocessing overrides.

        Returns:
            ImageEmbeddingResponse: Ordered vectors and compatibility metadata.
        """
        started = perf_counter()
        kwargs = request.model_dump()
        inputs, _ = self.preprocess(**kwargs)
        features = self._model.forward_embedding(
            inputs, output_type=request.output_type
        )
        info = self._embedding_metadata(
            features=features, output_type=request.output_type, kwargs=kwargs
        )
        response = ImageEmbeddingResponse(
            embeddings=features.detach().cpu().float().tolist(),
            embedding_info=info,
            time=perf_counter() - started,
            inference_id=request.id,
        )

        return response

    def run_tensor_native_embeddings(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        *,
        input_color_format: str = "bgr",
        output_type: str = "feature_vector",
        **kwargs,
    ) -> dict:
        """Extract embeddings while retaining tensor inputs and outputs on device.

        Args:
            images: Materialized tensor or NumPy images.
            input_color_format: Color ordering of the supplied images.
            output_type: Feature vector or pre-activation logits.
            **kwargs: Preprocessing overrides accepted by the model.

        Returns:
            Batched embedding tensor and compatibility metadata.
        """
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        mapped_kwargs["input_color_format"] = input_color_format
        inputs = self._model.pre_process(images, **mapped_kwargs)
        features = self._model.forward_embedding(inputs, output_type=output_type)
        info = self._embedding_metadata(
            features=features, output_type=output_type, kwargs=kwargs
        )
        result = {
            "embeddings": features.detach(),
            "embedding_info": info.model_dump(exclude_none=True),
        }

        return result

    def _embedding_metadata(self, *, features, output_type, kwargs):
        config = self._model._inference_config
        preprocessing = {
            "image_pre_processing": config.image_pre_processing.model_dump(mode="json"),
            "network_input": config.network_input.model_dump(mode="json"),
            "overrides": {
                key: kwargs.get(key, False)
                for key in (
                    "disable_preproc_auto_orient",
                    "disable_preproc_contrast",
                    "disable_preproc_grayscale",
                    "disable_preproc_static_crop",
                )
            },
        }
        info = make_embedding_info(
            model_id=self._embedding_model_id,
            feature_info=self._model.get_embedding_info(output_type),
            preprocessing=preprocessing,
            backend=type(self._model).__name__,
            precision=str(features.dtype),
            dimension=features.shape[1],
        )
        return info

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> Union[ClassificationPrediction, List[MultiLabelClassificationPrediction]]:
        caller_color_format = kwargs.pop("input_color_format", None)
        kwargs = self.map_inference_kwargs(kwargs)
        kwargs["input_color_format"] = caller_color_format
        return self._model(images, **kwargs)

    def map_inference_kwargs(self, kwargs: dict) -> dict:
        kwargs["input_color_format"] = "bgr"
        pre_processing_overrides = PreProcessingOverrides(
            disable_contrast_enhancement=kwargs.get("disable_preproc_contrast", False),
            disable_grayscale=kwargs.get("disable_preproc_grayscale", False),
            disable_static_crop=kwargs.get("disable_preproc_static_crop", False),
        )
        kwargs["pre_processing_overrides"] = pre_processing_overrides
        return kwargs

    def preprocess(self, image: Any, **kwargs):
        is_batch = isinstance(image, list)
        images = image if is_batch else [image]
        np_images: List[np.ndarray] = [
            load_image_bgr(
                v,
                disable_preproc_auto_orient=kwargs.get(
                    "disable_preproc_auto_orient", False
                ),
            )
            for v in images
        ]
        images_shapes = [i.shape[:2] for i in np_images]
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        return self._model.pre_process(np_images, **mapped_kwargs), images_shapes

    def predict(self, img_in, **kwargs):
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        return self._model.forward(img_in, **mapped_kwargs)

    def postprocess(
        self,
        predictions: torch.Tensor,
        returned_metadata: List[Tuple[int, int]],
        **kwargs,
    ) -> Union[
        List[MultiLabelClassificationInferenceResponse],
        List[ClassificationInferenceResponse],
    ]:
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        if isinstance(self._model, MultiLabelClassificationModel):
            post_processed_predictions = self._model.post_process(
                predictions, **mapped_kwargs
            )
            return prepare_multi_label_classification_response(
                post_processed_predictions,
                image_sizes=returned_metadata,
                class_names=self.class_names,
            )
        # Single-label classification: top-1 always wins regardless of
        # confidence, so per-class refinement isn't meaningful here. The base
        # class deliberately opts out of recommendedParameters entirely. The
        # response builder still uses the confidence as a cutoff that decides
        # which alternative classes show up — string-valued "best"/"default"
        # have no meaningful mapping here, so fall back to 0.5.
        post_processed_predictions = self._model.post_process(
            predictions, **mapped_kwargs
        )
        raw_confidence = kwargs.get("confidence")
        confidence_threshold = (
            raw_confidence if isinstance(raw_confidence, (int, float)) else 0.5
        )
        return prepare_classification_response(
            post_processed_predictions,
            image_sizes=returned_metadata,
            class_names=self.class_names,
            confidence_threshold=confidence_threshold,
        )

    def clear_cache(self, delete_from_disk: bool = True) -> None:
        """Clears any cache if necessary. TODO: Implement this to delete the cache from the experimental model.

        Args:
            delete_from_disk (bool, optional): Whether to delete cached files from disk. Defaults to True.
        """
        pass

    def infer_from_request(
        self,
        request: ClassificationInferenceRequest,
    ) -> Union[List[InferenceResponse], InferenceResponse]:
        """
        Handle an inference request to produce an appropriate response.

        Args:
            request (ClassificationInferenceRequest): The request object encapsulating the image(s) and relevant parameters.

        Returns:
            Union[List[InferenceResponse], InferenceResponse]: The response object(s) containing the predictions, visualization, and other pertinent details. If a list of images was provided, a list of responses is returned. Otherwise, a single response is returned.

        Notes:
            - Starts a timer at the beginning to calculate inference time.
            - Processes the image(s) through the `infer` method.
            - Generates the appropriate response object(s) using `make_response`.
            - Calculates and sets the time taken for inference.
            - If visualization is requested, the predictions are drawn on the image.
        """
        t1 = perf_counter()
        responses = self.infer(**request.dict(), return_image_dims=True)
        for response in responses:
            response.time = perf_counter() - t1
            response.inference_id = getattr(request, "id", None)

        if request.visualize_predictions:
            for response in responses:
                response.visualization = draw_predictions(
                    request, response, self.class_names
                )

        if not isinstance(request.image, list):
            responses = responses[0]

        self._attach_resolved_model_metadata(responses)
        return responses


def prepare_multi_label_classification_response(
    post_processed_predictions: List[MultiLabelClassificationPrediction],
    image_sizes: List[Tuple[int, int]],
    class_names: List[str],
) -> List[MultiLabelClassificationInferenceResponse]:
    """Build the API response from a model's post-processed predictions.

    `prediction.class_ids` is the authoritative list of "passed" classes —
    the model's `post_process` already applied the
    full priority chain (user → per-class → global → default), so the
    response builder doesn't re-threshold here. The full per-class score
    vector is still emitted in `image_predictions_dict` for UI display.
    """
    results = []
    for prediction, image_size in zip(post_processed_predictions, image_sizes):
        class_confidences = _reshape_classification_confidences(
            confidence=prediction.confidence.cpu(),
            expected_num_images=1,
            class_names=class_names,
        )[0].tolist()
        image_predictions_dict = {
            class_names[class_id]: {
                "confidence": confidence,
                "class_id": class_id,
            }
            for class_id, confidence in enumerate(class_confidences)
        }
        predicted_classes = [
            class_names[class_id] for class_id in prediction.class_ids.tolist()
        ]
        results.append(
            MultiLabelClassificationInferenceResponse(
                predictions=image_predictions_dict,
                predicted_classes=predicted_classes,
                image=InferenceResponseImage(width=image_size[1], height=image_size[0]),
                # essentially pushing a dummy values as I have no intention breaking the new API for the sake of delivering value that has no practical use
            )
        )
    return results


def prepare_classification_response(
    post_processed_predictions: ClassificationPrediction,
    image_sizes: List[Tuple[int, int]],
    class_names: List[str],
    confidence_threshold: float,
) -> List[ClassificationInferenceResponse]:
    responses = []
    batch_confidences = _reshape_classification_confidences(
        confidence=post_processed_predictions.confidence.cpu(),
        expected_num_images=len(image_sizes),
        class_names=class_names,
    )
    for classes_confidence, image_size in zip(batch_confidences.tolist(), image_sizes):
        individual_classes_predictions = []
        for i, cls_name in enumerate(class_names):
            class_score = float(classes_confidence[i])
            if class_score < confidence_threshold:
                continue
            class_prediction = {
                "class_id": i,
                "class": cls_name,
                "confidence": round(class_score, 4),
            }
            individual_classes_predictions.append(class_prediction)
        individual_classes_predictions = sorted(
            individual_classes_predictions, key=lambda x: x["confidence"], reverse=True
        )
        response = ClassificationInferenceResponse(
            image=InferenceResponseImage(width=image_size[1], height=image_size[0]),
            # essentially pushing a dummy values as I have no intention breaking the new API for the sake of delivering value that has no practical use
            predictions=individual_classes_predictions,
            top=(
                individual_classes_predictions[0]["class"]
                if individual_classes_predictions
                else ""
            ),
            confidence=(
                individual_classes_predictions[0]["confidence"]
                if individual_classes_predictions
                else 0.0
            ),
        )
        responses.append(response)
    return responses


def _reshape_classification_confidences(
    confidence: torch.Tensor,
    expected_num_images: int,
    class_names: List[str],
) -> torch.Tensor:
    expected_num_classes = len(class_names)
    expected_num_scores = expected_num_images * expected_num_classes
    actual_num_scores = confidence.numel()
    if actual_num_scores != expected_num_scores:
        raise PostProcessingError(
            "Classification model output has shape "
            f"{tuple(confidence.shape)} containing {actual_num_scores} confidence "
            f"score(s), but response metadata expects {expected_num_images} image(s) "
            f"x {expected_num_classes} class name(s) = {expected_num_scores} score(s). "
            "This usually means the model package class names metadata does not match "
            "the classifier head."
        )
    return confidence.reshape(expected_num_images, expected_num_classes)


class InferenceModelsAnomalyDetectionAdapter(InferenceModelsClassificationAdapter):
    """Serves PatchCore and FoundAD through the classification route."""

    def infer_from_request(
        self,
        request: ClassificationInferenceRequest,
    ) -> Union[List[InferenceResponse], InferenceResponse]:
        # The classification request defaults confidence to 0.4; a caller who sends
        # none gets the model-eval recommendation instead.
        if "confidence" not in request.model_fields_set:
            request = request.model_copy(update={"confidence": "best"})
        return super().infer_from_request(request)

    def postprocess(
        self,
        predictions: Any,
        returned_metadata: List[Tuple[int, int]],
        **kwargs,
    ) -> List[AnomalyDetectionResponse]:
        post_processed_predictions = self._model.post_process(
            predictions,
            include_anomaly_map=kwargs.get("include_anomaly_map", False),
            confidence=kwargs["confidence"],
        )
        return prepare_anomaly_detection_response(
            post_processed_predictions,
            image_sizes=returned_metadata,
            class_names=self.class_names,
        )


def prepare_anomaly_detection_response(
    post_processed_predictions: ClassificationPrediction,
    image_sizes: List[Tuple[int, int]],
    class_names: List[str],
) -> List[AnomalyDetectionResponse]:
    # The request confidence decides the verdict instead of filtering classes, so
    # both classes are always reported, the decided one first.
    batch_confidences = _reshape_classification_confidences(
        confidence=post_processed_predictions.confidence.cpu(),
        expected_num_images=len(image_sizes),
        class_names=class_names,
    )
    responses = []
    for classes_confidence, top_class_id, image_metadata, image_size in zip(
        batch_confidences.tolist(),
        post_processed_predictions.class_id.tolist(),
        post_processed_predictions.images_metadata,
        image_sizes,
    ):
        class_predictions = [
            {
                "class_id": class_id,
                "class": class_names[class_id],
                "confidence": round(classes_confidence[class_id], 4),
            }
            for class_id in (top_class_id, 1 - top_class_id)
        ]
        anomaly_map = image_metadata.get("anomaly_map")
        responses.append(
            AnomalyDetectionResponse(
                image=InferenceResponseImage(width=image_size[1], height=image_size[0]),
                predictions=class_predictions,
                top=class_predictions[0]["class"],
                confidence=class_predictions[0]["confidence"],
                anomaly_score=image_metadata["anomaly_score"],
                anomaly_threshold=image_metadata["anomaly_threshold"],
                anomaly_scale=image_metadata["anomaly_scale"],
                is_anomalous=image_metadata["is_anomalous"],
                anomaly_map=(
                    AnomalyMapPayload(**encode_anomaly_map(anomaly_map))
                    if anomaly_map is not None
                    else None
                ),
            )
        )
    return responses


def draw_predictions(inference_request, inference_response, class_names: List[str]):
    """Draw prediction visuals on an image.

    This method overlays the predictions on the input image, including drawing rectangles and text to visualize the predicted classes.

    Args:
        inference_request: The request object containing the image and parameters.
        inference_response: The response object containing the predictions and other details.
        class_names: List of class names corresponding to the model's classes.

    Returns:
        bytes: The bytes of the visualized image in JPEG format.
    """
    image = load_image_rgb(inference_request.image)
    image = Image.fromarray(image)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    class_id_2_color = {
        i: DEFAULT_COLOR_PALETTE[i % len(DEFAULT_COLOR_PALETTE)]
        for i, class_name in enumerate(class_names)
    }
    if isinstance(inference_response.predictions, list):
        prediction = inference_response.predictions[0]
        color = class_id_2_color.get(prediction.class_id, "#4892EA")
        draw.rectangle(
            [0, 0, image.size[1], image.size[0]],
            outline=color,
            width=inference_request.visualization_stroke_width,
        )
        text = f"{prediction.class_id} - {prediction.class_name} {prediction.confidence:.2f}"
        text_size = font.getbbox(text)

        # set button size + 10px margins
        button_size = (text_size[2] + 20, text_size[3] + 20)
        button_img = Image.new("RGBA", button_size, color)
        # put text on button with 10px margins
        button_draw = ImageDraw.Draw(button_img)
        button_draw.text((10, 10), text, font=font, fill=(255, 255, 255, 255))

        # put button on source image in position (0, 0)
        image.paste(button_img, (0, 0))
    else:
        if len(inference_response.predictions) > 0:
            box_color = "#4892EA"
            draw.rectangle(
                [0, 0, image.size[1], image.size[0]],
                outline=box_color,
                width=inference_request.visualization_stroke_width,
            )
        row = 0
        predictions = [
            (cls_name, pred)
            for cls_name, pred in inference_response.predictions.items()
        ]
        predictions = sorted(predictions, key=lambda x: x[1].confidence, reverse=True)
        for i, (cls_name, pred) in enumerate(predictions):
            color = class_id_2_color.get(cls_name, "#4892EA")
            text = f"{cls_name} {pred.confidence:.2f}"
            text_size = font.getbbox(text)

            # set button size + 10px margins
            button_size = (text_size[2] + 20, text_size[3] + 20)
            button_img = Image.new("RGBA", button_size, color)
            # put text on button with 10px margins
            button_draw = ImageDraw.Draw(button_img)
            button_draw.text((10, 10), text, font=font, fill=(255, 255, 255, 255))

            # put button on source image in position (0, 0)
            image.paste(button_img, (0, row))
            row += button_size[1]

    buffered = BytesIO()
    image = image.convert("RGB")
    image.save(buffered, format="JPEG")
    return buffered.getvalue()


class InferenceModelsSemanticSegmentationAdapter(Model):
    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}

        self.api_key = api_key if api_key else API_KEY
        model_id = resolve_roboflow_model_alias(model_id=model_id)

        self.task_type = "semantic-segmentation"

        extra_weights_provider_headers = get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        backend = _get_enabled_inference_models_backends()
        self._model: SemanticSegmentationModel = AutoModel.from_pretrained(
            model_id_or_path=model_id,
            api_key=self.api_key,
            allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
            allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
            weights_provider_extra_headers=extra_weights_provider_headers,
            backend=backend,
            rf_detr_max_input_resolution=RFDETR_ONNX_MAX_RESOLUTION,
            **kwargs,
        )
        fixed_input_hw = _fixed_input_hw_from_backend(self._model)
        if fixed_input_hw:
            self.img_size_h, self.img_size_w = fixed_input_hw
        self.class_names = list(self._model.class_names)

    @property
    def class_map(self):
        # match segment.roboflow.com
        return {str(k): v for k, v in enumerate(self.class_names)}

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[SemanticSegmentationResult]:
        caller_color_format = kwargs.pop("input_color_format", None)
        kwargs = self.map_inference_kwargs(kwargs)
        kwargs["input_color_format"] = caller_color_format
        return self._model(images, **kwargs)

    def map_inference_kwargs(self, kwargs: dict) -> dict:
        kwargs["input_color_format"] = "bgr"
        pre_processing_overrides = PreProcessingOverrides(
            disable_contrast_enhancement=kwargs.get("disable_preproc_contrast", False),
            disable_grayscale=kwargs.get("disable_preproc_grayscale", False),
            disable_static_crop=kwargs.get("disable_preproc_static_crop", False),
        )
        kwargs["pre_processing_overrides"] = pre_processing_overrides
        return kwargs

    def preprocess(self, image: Any, **kwargs):
        is_batch = isinstance(image, list)
        images = image if is_batch else [image]
        np_images: List[np.ndarray] = [
            load_image_bgr(
                v,
                disable_preproc_auto_orient=kwargs.get(
                    "disable_preproc_auto_orient", False
                ),
            )
            for v in images
        ]
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        return self._model.pre_process(np_images, **mapped_kwargs)

    def predict(self, img_in, **kwargs):
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        return self._model.forward(img_in, **mapped_kwargs)

    def postprocess(
        self,
        predictions: torch.Tensor,
        preprocess_return_metadata: PreprocessingMetadata,
        **kwargs,
    ) -> List[SemanticSegmentationInferenceResponse]:
        numpy_masks = kwargs.get("response_mask_format") == "numpy"
        mapped_kwargs = self.map_inference_kwargs(kwargs)
        segmentation_results = self._model.post_process(
            predictions, preprocess_return_metadata, **mapped_kwargs
        )

        responses: List[SemanticSegmentationInferenceResponse] = []
        for preproc_metadata, segmentation in zip(
            preprocess_return_metadata, segmentation_results
        ):
            height = preproc_metadata.original_size.height
            width = preproc_metadata.original_size.width
            response_image = InferenceResponseImage(width=width, height=height)
            # WARNING! This way of conversion is hazardous - first of all, if background class is not in class names,
            # for certain pre-processing, we end up with -1 values which will be wrapped to 255 - second of all,
            # we can support only 256 classes - those constraints should be fine until inference 2.0
            segmentation_map_u8 = segmentation.segmentation_map.to(torch.uint8)
            confidence_u8 = (segmentation.confidence * 255).to(torch.uint8)
            if numpy_masks:
                # In-process fast path: skip the full-resolution PNG encode.
                # json-mode serialization (model_dump_json / FastAPI
                # response_model) lazily encodes these arrays to base64 PNG,
                # but the python-dump + orjson wire boundaries do NOT run
                # field serializers - they must coerce the request first via
                # ensure_wire_safe_mask_format (entities/requests/inference).
                segmentation_mask = segmentation_map_u8.cpu().numpy()
                confidence_mask = confidence_u8.cpu().numpy()
            else:
                segmentation_mask = self.img_to_b64_str(segmentation_map_u8)
                confidence_mask = self.img_to_b64_str(confidence_u8)
            response_predictions = SemanticSegmentationPrediction(
                segmentation_mask=segmentation_mask,
                confidence_mask=confidence_mask,
                class_map=self.class_map,
                present_class_ids=present_class_ids_from_label_map(segmentation_map_u8),
                image=dict(response_image),
            )
            response = SemanticSegmentationInferenceResponse(
                predictions=response_predictions,
                image=response_image,
            )
            responses.append(response)
        return responses

    def clear_cache(self, delete_from_disk: bool = True) -> None:
        """Clears any cache if necessary. TODO: Implement this to delete the cache from the experimental model.

        Args:
            delete_from_disk (bool, optional): Whether to delete cached files from disk. Defaults to True.
        """
        pass

    def img_to_b64_str(self, img: torch.Tensor) -> str:
        if img.dtype != torch.uint8:
            raise ValueError(
                f"img_to_b64_str requires uint8 tensor but got dtype {img.dtype}"
            )

        img = Image.fromarray(img.cpu().numpy())
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")

        img_str = base64.b64encode(buffered.getvalue())
        img_str = img_str.decode("ascii")

        return img_str

    def draw_predictions(
        self,
        inference_request: InferenceRequest,
        inference_response: InferenceResponse,
    ) -> bytes:
        raise NotImplementedError(
            "draw_predictions(...) is not implemented for semantic segmentation models - responses contain "
            "visualization already."
        )


class InferenceModelsDepthEstimationAdapter(Model):
    """Serves any `inference_models` DepthEstimationModel (e.g. YOLO26-depth)
    behind the depth-estimation contract shared with the DepthAnything
    adapters: per-image min-max-normalized depth plus a viridis
    visualization."""

    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__()

        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}

        self.api_key = api_key if api_key else API_KEY
        model_id = resolve_roboflow_model_alias(model_id=model_id)

        self.task_type = "depth-estimation"

        extra_weights_provider_headers = get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        backend = list(
            VALID_INFERENCE_MODELS_BACKENDS.difference(
                DISABLED_INFERENCE_MODELS_BACKENDS
            )
        )
        self._model: DepthEstimationModel = AutoModel.from_pretrained(
            model_id_or_path=model_id,
            api_key=self.api_key,
            allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
            allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
            weights_provider_extra_headers=extra_weights_provider_headers,
            backend=backend,
            **kwargs,
        )
        fixed_input_hw = _fixed_input_hw_from_backend(self._model)
        if fixed_input_hw:
            self.img_size_h, self.img_size_w = fixed_input_hw

    def run_tensor_native_inference(
        self,
        images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
        **kwargs,
    ) -> List[torch.Tensor]:
        caller_color_format = kwargs.pop("input_color_format", None)
        kwargs = self.map_inference_kwargs(kwargs)
        kwargs["input_color_format"] = caller_color_format
        depth_maps = self._model(images, **kwargs)
        # Models behind this adapter (YOLO26-depth) emit metric depth, where
        # larger means FARTHER. The tensor-native depth contract mirrors the
        # DepthAnything adapters: raw per-image maps in which larger means
        # CLOSER, with the caller (depth-estimation block) applying
        # `(map - min) / (max - min)` itself. Negate so that formula reproduces
        # this adapter's numpy-path `(max - map) / (max - min)` exactly.
        return [-depth_map for depth_map in depth_maps]

    def map_inference_kwargs(self, kwargs: dict) -> dict:
        kwargs["input_color_format"] = "bgr"
        pre_processing_overrides = PreProcessingOverrides(
            disable_contrast_enhancement=kwargs.get("disable_preproc_contrast", False),
            disable_grayscale=kwargs.get("disable_preproc_grayscale", False),
            disable_static_crop=kwargs.get("disable_preproc_static_crop", False),
        )
        kwargs["pre_processing_overrides"] = pre_processing_overrides
        return kwargs

    def preprocess(self, image: Any, **kwargs):
        if isinstance(image, list):
            raise ValueError("Depth estimation does not support batched inference.")
        np_image = load_image_bgr(
            image,
            disable_preproc_auto_orient=kwargs.get(
                "disable_preproc_auto_orient", False
            ),
        )
        return np_image, PreprocessReturnMetadata(
            {"image_dims": (np_image.shape[1], np_image.shape[0])}
        )

    def predict(self, inputs: np.ndarray, **kwargs) -> Tuple[dict]:
        import matplotlib.pyplot as plt

        predictions = self._model(inputs)[0]
        depth_map = predictions.to(torch.float32).cpu().numpy()
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        if depth_max == depth_min:
            raise ValueError("Depth map has no variation (min equals max)")
        # The endpoint exposes an ordinal proximity map where larger means
        # closer. Reverse metric depth while normalizing so all supported
        # models share the same range, direction, and near-to-far ordering.
        normalized_depth = (depth_max - depth_map) / (depth_max - depth_min)

        depth_for_viz = (normalized_depth * 255.0).astype(np.uint8)
        cmap = plt.get_cmap("viridis")
        colored_depth = (cmap(depth_for_viz)[:, :, :3] * 255).astype(np.uint8)

        parent_metadata = ImageParentMetadata(parent_id=f"{uuid4()}")
        colored_depth_image = WorkflowImageData(
            numpy_image=colored_depth, parent_metadata=parent_metadata
        )
        result = {
            "image": colored_depth_image,
            "normalized_depth": normalized_depth,
        }
        return (result,)

    def postprocess(
        self,
        predictions: Tuple[dict],
        preprocess_return_metadata: PreprocessReturnMetadata,
        **kwargs,
    ) -> List[LMMInferenceResponse]:
        image_dims = preprocess_return_metadata["image_dims"]
        response = LMMInferenceResponse(
            response=predictions[0],
            image=InferenceResponseImage(width=image_dims[0], height=image_dims[1]),
        )
        return [response]

    def clear_cache(self, delete_from_disk: bool = True) -> None:
        pass


class InferenceModelsActionRecognitionAdapter(Model):
    """Serves a clip to an action recognition model, one window at a time.

    The model declares how a clip is cut and sampled, so a caller never states
    a window length or a frame rate. Windows tile from the start of the clip
    and the trailing remainder is dropped, which is how training validates.
    """

    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__()
        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}
        self.api_key = api_key if api_key else API_KEY
        self.task_type = "action-recognition"
        self._model: ActionRecognitionModel = load_action_recognition_model(
            model_id=model_id, api_key=self.api_key, **kwargs
        )

    def infer_from_request(
        self,
        request: ActionRecognitionInferenceRequest,
        *,
        processing_control: Optional[VideoProcessingControl] = None,
    ) -> ActionRecognitionInferenceResponse:
        started = perf_counter()
        control = processing_control or VideoProcessingControl(
            timeout_seconds=ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS
        )
        control.check()
        sampling = self._model.video_sampling
        default_confidence = getattr(self._model, "confidence_threshold", None)
        class_filter = request.class_filter or None
        result_budget = ActionRecognitionResultBudget(
            max_candidates=MAX_ACTION_RECOGNITION_CANDIDATES,
            max_bytes=MAX_ACTION_RECOGNITION_RESPONSE_BYTES,
        )
        # Only a model that carries its own class list has ids to report. A
        # request filter is not a vocabulary: a zero-shot model ignores it and
        # answers in its own words, so a caption that happens to match one of
        # the requested names would otherwise be given that name's index.
        id_vocabulary = self._model.class_names or None
        threshold = None
        per_class_thresholds = None
        if self._model.supports_confidence:
            thresholds = ConfidenceFilter(
                confidence=(
                    "default" if request.confidence is None else request.confidence
                ),
                recommended_parameters=getattr(
                    self._model, "recommended_parameters", None
                ),
                default_confidence=default_confidence,
            ).get_threshold(id_vocabulary or [])
            if isinstance(thresholds, torch.Tensor):
                per_class_thresholds = dict(zip(id_vocabulary, thresholds.tolist()))
            else:
                threshold = thresholds
        with video_source_path(
            video_type=request.video.type, value=request.video.value
        ) as path, ExitStack() as cleanup:
            control.check()
            # An inference-models release older than the field has no such model.
            if getattr(sampling, "dense_clips", None) is not None:
                return self._infer_from_video_file(
                    path=path,
                    request=request,
                    control=control,
                    result_budget=result_budget,
                    started=started,
                    class_filter=class_filter,
                    id_vocabulary=id_vocabulary,
                    threshold=threshold,
                    per_class_thresholds=per_class_thresholds,
                )

            source_fps, frame_count = probe_video(path=path)
            _ensure_clip_fits_the_duration_cap(
                frame_count=frame_count, source_fps=source_fps
            )
            windows = plan_windows(
                frame_count=frame_count,
                source_fps=source_fps,
                sampling=sampling,
            )
            timeline: List[ActionRecognitionPrediction] = []
            candidates = (
                []
                if request.include_candidates and self._model.supports_confidence
                else None
            )
            if candidates is not None:
                estimate = self._model.estimate_candidate_count(
                    sum(len(window.frame_indices) for window in windows),
                    class_names=class_filter,
                )
                if estimate is not None:
                    result_budget.check_candidate_count(estimate)
            windows_classified = 0
            frame_transform = getattr(self._model, "frame_storage_transform", None)
            decode_kwargs = (
                {"frame_transform": frame_transform}
                if frame_transform is not None
                else {"max_frame_side": effective_max_frame_side(sampling)}
            )
            decode_state = VideoDecodeState()
            window_limits = [
                min(
                    frame_count,
                    round(
                        window.frame_indices[0]
                        + (
                            window.duration_seconds
                            if window.duration_seconds is not None
                            else len(window.frame_indices) / window.sample_fps
                        )
                        * source_fps
                    ),
                )
                for window in windows
            ]
            window_frames = cleanup.enter_context(
                closing(
                    read_frame_windows(
                        path=path,
                        windows=[window.frame_indices for window in windows],
                        decode_state=decode_state,
                        window_end_frames=window_limits,
                        check_cancelled=control.check,
                        **decode_kwargs,
                    )
                )
            )
            for window, planned_limit, frames in zip(
                windows, window_limits, window_frames
            ):
                control.check()
                if len(frames) < max(1, sampling.min_frames):
                    continue
                windows_classified += 1
                # A window's segments index its own frames; the timeline
                # counts the clip's.
                infer_kwargs = {}
                window_frame_limit = min(
                    planned_limit,
                    (
                        decode_state.frame_count
                        if decode_state.reached_end
                        else frame_count
                    ),
                )
                window_duration_seconds = getattr(window, "duration_seconds", None)
                if (
                    self._model.supports_observed_duration
                    and window_duration_seconds is not None
                ):
                    infer_kwargs["duration_seconds"] = min(
                        window_duration_seconds,
                        (window_frame_limit - window.frame_indices[0]) / source_fps,
                    )
                if self._model.supports_confidence:
                    infer_kwargs["confidence"] = (
                        0.0
                        if request.include_candidates
                        else (
                            "default"
                            if request.confidence is None
                            else request.confidence
                        )
                    )
                segments = self._model.infer(
                    frames=frames,
                    class_names=class_filter,
                    fps=window.sample_fps,
                    check_cancelled=control.check,
                    **infer_kwargs,
                )
                control.check()
                if candidates is not None:
                    result_budget.check_candidate_count(len(segments))
                    candidate_start = len(candidates)
                    merge_window_segments(
                        timeline=candidates,
                        frame_numbers=window.frame_indices[: len(frames)],
                        segments=segments,
                        id_vocabulary=id_vocabulary,
                        stride=source_fps / window.sample_fps,
                        sample_stride=source_fps / window.sample_fps,
                        frame_limit=window_frame_limit,
                        merge=False,
                    )
                    result_budget.add_candidates(candidates[candidate_start:])
                    segment_thresholds = (
                        torch.tensor(
                            [
                                per_class_thresholds[segment.class_name]
                                for segment in segments
                            ],
                            dtype=torch.float32,
                        )
                        if per_class_thresholds is not None
                        else threshold
                    )
                    keep = torch.ge(
                        torch.tensor(
                            [segment.confidence for segment in segments],
                            dtype=torch.float32,
                        ),
                        torch.as_tensor(segment_thresholds, dtype=torch.float32),
                    ).tolist()
                    segments = [
                        segment for segment, accepted in zip(segments, keep) if accepted
                    ]
                merge_window_segments(
                    timeline=timeline,
                    frame_numbers=window.frame_indices[: len(frames)],
                    segments=segments,
                    id_vocabulary=id_vocabulary,
                    stride=max(1.0, source_fps / window.sample_fps),
                    frame_limit=window_frame_limit,
                    sample_stride=source_fps / window.sample_fps,
                )
                result_budget.check_response(
                    timeline,
                    {
                        "per_class_confidence_thresholds": per_class_thresholds,
                    },
                )
            if decode_state.reached_end:
                frame_count = decode_state.frame_count
            timeline.sort(key=lambda entry: (entry.start_frame_idx, entry.class_id))
            processing_time = perf_counter() - started
        return self._build_response(
            processing_time=processing_time,
            timeline=timeline,
            candidates=candidates,
            source_fps=source_fps,
            frame_count=frame_count,
            windows_classified=windows_classified,
            threshold=threshold,
            per_class_thresholds=per_class_thresholds,
            control=control,
            result_budget=result_budget,
        )

    def _infer_from_video_file(
        self,
        *,
        path: str,
        request: ActionRecognitionInferenceRequest,
        control: VideoProcessingControl,
        result_budget: ActionRecognitionResultBudget,
        started: float,
        class_filter: Optional[List[str]],
        id_vocabulary: Optional[List[str]],
        threshold: Optional[float],
        per_class_thresholds: Optional[Dict[str, float]],
    ) -> ActionRecognitionInferenceResponse:
        """Serve a model that reads the whole file rather than sampled windows.

        The model decodes the clip itself, so nothing is probed or windowed
        here and the model's spans already count the clip's frames. The
        duration cap is passed down and enforced as the frames are decoded.
        """
        from inference_models.errors import VideoLimitError

        try:
            result = self._model.infer_video(
                path=path,
                class_names=class_filter,
                confidence=(
                    0.0
                    if request.include_candidates
                    else (
                        "default" if request.confidence is None else request.confidence
                    )
                ),
                duration_limit_seconds=(
                    MAX_VIDEO_DURATION_SECONDS
                    if MAX_VIDEO_DURATION_SECONDS >= 0
                    else None
                ),
                check_cancelled=control.check,
            )
        except VideoLimitError as error:
            raise PayloadTooLargeError(
                message=str(error), public_message=str(error)
            ) from error
        control.check()
        class_ids = (
            {class_name: index for index, class_name in enumerate(id_vocabulary)}
            if id_vocabulary is not None
            else {}
        )
        predictions = [
            ActionRecognitionPrediction(
                class_id=class_ids.get(segment.class_name, -1),
                class_name=segment.class_name,
                confidence=segment.confidence,
                start_frame_idx=segment.start_frame_idx,
                end_frame_idx=segment.end_frame_idx,
            )
            for segment in result.predictions
        ]
        timeline = predictions
        candidates = None
        if request.include_candidates:
            # Candidates were fetched unfiltered; the timeline keeps those at
            # or above the threshold the request resolved to.
            candidates = predictions
            result_budget.add_candidates(candidates)
            timeline = [
                prediction
                for prediction in candidates
                if prediction.confidence
                >= (
                    per_class_thresholds[prediction.class_name]
                    if per_class_thresholds is not None
                    else threshold
                )
            ]
        return self._build_response(
            processing_time=perf_counter() - started,
            timeline=timeline,
            candidates=candidates,
            source_fps=result.source_fps,
            frame_count=result.frame_count,
            windows_classified=result.windows_classified,
            threshold=threshold,
            per_class_thresholds=per_class_thresholds,
            control=control,
            result_budget=result_budget,
        )

    def _build_response(
        self,
        *,
        processing_time: float,
        timeline: List[ActionRecognitionPrediction],
        candidates: Optional[List[ActionRecognitionPrediction]],
        source_fps: float,
        frame_count: int,
        windows_classified: int,
        threshold: Optional[float],
        per_class_thresholds: Optional[Dict[str, float]],
        control: VideoProcessingControl,
        result_budget: ActionRecognitionResultBudget,
    ) -> ActionRecognitionInferenceResponse:
        response = ActionRecognitionInferenceResponse(
            time=processing_time,
            timeline=timeline,
            source_fps=source_fps,
            frame_count=frame_count,
            windows_classified=windows_classified,
            span_semantics=getattr(self._model, "span_semantics", "instances"),
            confidence_threshold=threshold,
            per_class_confidence_thresholds=per_class_thresholds,
            candidates=candidates,
        )
        self._attach_resolved_model_metadata(response)
        control.check()
        result_budget.check_response(
            timeline,
            response.model_dump(mode="json", exclude={"timeline", "candidates"}),
        )
        return response

    def preprocess(self, *args, **kwargs):
        raise NotImplementedError(
            "Action recognition reads a clip through infer_from_request."
        )

    def predict(self, *args, **kwargs):
        raise NotImplementedError(
            "Action recognition reads a clip through infer_from_request."
        )

    def postprocess(self, *args, **kwargs):
        raise NotImplementedError(
            "Action recognition reads a clip through infer_from_request."
        )

    def clear_cache(self, delete_from_disk: bool = True) -> None:
        pass


def _ensure_clip_fits_the_duration_cap(frame_count: int, source_fps: float) -> None:
    """Refuse a clip longer than the deployment serves in one request.

    Each window is a model call, so a request's running time grows with the
    clip. The size cap bounds bytes, not time: a low-bitrate file well under
    it can run for an hour. The duration is the quantity a caller can see
    and cut to, so that is what the limit names.
    """
    if MAX_VIDEO_DURATION_SECONDS < 0:
        return
    duration_seconds = frame_count / source_fps
    if duration_seconds <= MAX_VIDEO_DURATION_SECONDS:
        return
    message = (
        f"Video runs {duration_seconds:.1f} s. This server classifies at most "
        f"{MAX_VIDEO_DURATION_SECONDS:.0f} s in one request. Send a shorter "
        f"clip, or raise MAX_VIDEO_DURATION_SECONDS on the server."
    )
    raise PayloadTooLargeError(message=message, public_message=message)


def load_action_recognition_model(
    model_id: str, api_key: Optional[str] = None, **kwargs
) -> ActionRecognitionModel:
    """Load a model for this task the way every entry point loads it.

    The HTTP adapter and the workflow block both come through here, so one
    model id cannot resolve to different weights, or load under different
    trust settings, depending on which surface asked for it.

    Args:
        model_id: Roboflow model ID or local package directory.
        api_key: Key with access to the model.
        **kwargs: Additional model-loading options.

    Returns:
        A loaded action-recognition model.

    Raises:
        ModelDeploymentNotSupportedError: The model's architecture is disabled
            on this server.
    """
    model_id = resolve_roboflow_model_alias(model_id=model_id)
    disabled_model_types = {
        model_type: (name, flag)
        for model_types, name, flag, enabled in (
            (
                ("vjepa2-1-vitb-384", "vjepa2_1"),
                "V-JEPA 2.1",
                "VJEPA2_1_ENABLED",
                VJEPA2_1_ENABLED,
            ),
            (
                ("tridetplus-videomaev2-vitb",),
                "TriDet+",
                "TRIDETPLUS_ENABLED",
                TRIDETPLUS_ENABLED,
            ),
        )
        if not enabled
        for model_type in model_types
    }
    if disabled_model_types:
        from inference.core.registries.roboflow import get_model_type

        _, model_type = get_model_type(
            model_id=model_id,
            api_key=api_key,
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        if model_type in disabled_model_types:
            name, flag = disabled_model_types[model_type]
            raise ModelDeploymentNotSupportedError(
                f"{name} is disabled on this server. Set {flag}=True "
                f"and restart the server to enable it."
            )
    loaded_model = AutoModel.from_pretrained(
        model_id_or_path=model_id,
        api_key=api_key,
        allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
        allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
        weights_provider_extra_headers=get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        ),
        backend=_get_enabled_inference_models_backends(),
        **kwargs,
    )
    return _as_action_recognition_model(model=loaded_model, model_id=model_id)


def _as_action_recognition_model(model: Any, model_id: str) -> ActionRecognitionModel:
    """Accept a model that already serves the task, or wrap a bare reasoner."""
    if isinstance(model, ActionRecognitionModel):
        return model
    from inference_models.models.cosmos3.cosmos3_action_recognition import (
        Cosmos3EdgeActionRecognition,
    )
    from inference_models.models.cosmos3.cosmos3_reasoner_hf import Cosmos3EdgeReasoner

    if isinstance(model, Cosmos3EdgeReasoner):
        return Cosmos3EdgeActionRecognition.from_reasoner(reasoner=model)
    raise ValueError(f"Model {model_id} does not support action recognition.")


class InferenceModelsOrientedObjectDetectionAdapter(
    InferenceModelsObjectDetectionAdapter
):
    """Serve native OBB packages through the shared image loading and request lifecycle."""

    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        super().__init__(model_id=model_id, api_key=api_key, **kwargs)
        self.task_type = "oriented-object-detection"
        self.img_size_h = self.img_size_w = self._model.resolution

    def postprocess(self, predictions, preprocess_return_metadata, **kwargs):
        """Serialize native tuples without converting them into axis-aligned boxes.

        Args:
            predictions: Raw three-output ONNX predictions.
            preprocess_return_metadata: Realized letterbox metadata.
            **kwargs: Confidence, cap and optional class filter.

        Returns:
            Native response for each input image.
        """
        from inference.core.entities.responses.inference import (
            OrientedObjectDetectionInferenceResponse,
            OrientedObjectDetectionPrediction,
        )

        results = self._model.post_process(
            predictions, preprocess_return_metadata, **kwargs
        )
        responses = []
        for result, meta in zip(results, preprocess_return_metadata):
            native = []
            for obb, confidence, class_id, heading in zip(
                result.obb.tolist(),
                result.confidence.tolist(),
                result.class_id.tolist(),
                result.heading.tolist(),
            ):
                name = self.class_names[class_id]
                if kwargs.get("class_filter") and name not in kwargs["class_filter"]:
                    continue
                native.append(
                    OrientedObjectDetectionPrediction(
                        obb=obb,
                        confidence=confidence,
                        class_id=class_id,
                        heading=heading,
                        detection_id=str(uuid4()),
                        **{"class": name},
                    )
                )
            responses.append(
                OrientedObjectDetectionInferenceResponse(
                    predictions=native,
                    image=InferenceResponseImage(
                        width=meta.original_size.width, height=meta.original_size.height
                    ),
                    class_heading=result.image_metadata["class_heading"],
                )
            )
        return responses

    def draw_predictions(self, inference_request, inference_response):
        """Render the native footprint and front on the request image.

        Args:
            inference_request: Image request.
            inference_response: Native prediction response.

        Returns:
            JPEG-encoded visualization bytes.
        """
        import math

        image = Image.fromarray(load_image_rgb(inference_request.image))
        draw = ImageDraw.Draw(image)
        for prediction in inference_response.predictions:
            cx, cy, width, height, angle = prediction.obb
            c, s = math.cos(angle), math.sin(angle)
            corners = [
                (cx + x * c - y * s, cy + x * s + y * c)
                for x, y in (
                    (-width / 2, -height / 2),
                    (width / 2, -height / 2),
                    (width / 2, height / 2),
                    (-width / 2, height / 2),
                )
            ]
            draw.line(corners + [corners[0]], fill="#A351FB", width=2)
            if prediction.heading:
                draw.line(
                    [(cx, cy), (cx + c * width / 2, cy + s * width / 2)],
                    fill="#FFB633",
                    width=3,
                )
        output = BytesIO()
        image.save(output, format="JPEG")
        return output.getvalue()
