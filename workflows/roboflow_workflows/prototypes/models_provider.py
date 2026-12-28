from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Union


class _Unset:
    """Sentinel type: 'the caller did not pass this argument at all'.

    Distinct from `None`: the adapter forwards `None` into the request exactly
    as the block used to, so a request field that rejects `None`
    (`multimask_output`, `enable_thinking`, `confidence`) or treats it
    differently from its default (`sam2_version_id`, `output_prob_thresh`,
    `enforce_dense_masks_in_inference_models`, `clip_version_id`) behaves as
    before. Every optional request argument of a `run_*` method that a block
    passes only sometimes defaults to UNSET.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "UNSET"


UNSET = _Unset()


@dataclass(slots=True)
class InferenceResultsDC:
    """What an inference call returns when the caller also needs the raw
    response objects - today only the rfdetr async stream handoff does
    (`run_instance_segmentation(..., return_raw_responses=True)`)."""

    predictions: List[dict] = field(default_factory=list)
    raw_responses: List[Any] = field(default_factory=list)


class ModelsProvider(Protocol):
    """The port through which Workflows reach models.

    Implemented in the Roboflow inference server by
    ``inference.core.interfaces.workflows_models_provider.ModelManagerModelsProvider``,
    an adapter over ``inference.core.managers.base.ModelManager`` bound at the
    composition roots. Declared here so that
    ``roboflow_workflows`` does not import the server package for a type
    annotation - that import alone pulls in FastAPI, the model registry, the
    cache, telemetry and usage tracking.

    Deliberately NOT ``runtime_checkable``: nothing does an ``isinstance``
    check against it, and a protocol carrying a data member cannot support one.

    ``add_model`` keeps ``**kwargs`` rather than naming ``endpoint_type``,
    ``countinference`` and ``service_secret`` explicitly. Workflows now pass
    the plain string constant ``CORE_MODEL_ENDPOINT_TYPE`` for ``endpoint_type``
    to avoid importing the server's ``ModelEndpointType`` enum; the server
    coerces it back as needed.

    The stream-pipeline members are prefixed because ``flush_stream_pipeline``,
    ``stream_pipeline_depth``, ``close_stream_pipeline`` and
    ``is_stream_pipelined`` are already a *block*-level duck-typed protocol that
    the executor and the server's stream handler call on step instances.

    Every member here takes plain arguments. The server implementation
    (`inference.core.interfaces.workflows_models_provider.ModelManagerModelsProvider`)
    builds the HTTP request objects; an `inference_sdk`-backed implementation
    can satisfy the same port for remote execution. Three families still return
    the server's response objects unchanged (SAM2/SAM3 predictions, the SAM3-3D
    object tree, the rfdetr async handoff) - those are `Any` by design; nothing
    about them is imported here.
    """

    content_addressed_artifact_cache: Any

    def add_model(
        self,
        model_id: str,
        api_key: str,
        model_id_alias: Optional[str] = None,
        **kwargs: Any,
    ) -> None: ...

    def load_action_recognition_model(
        self, model_id: str, api_key: Optional[str] = None, **kwargs: Any
    ) -> Any: ...

    def run_object_detection(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        class_agnostic_nms: Optional[bool] = None,
        class_filter: Optional[List[str]] = None,
        confidence: Optional[Union[float, str]] = None,
        iou_threshold: Optional[float] = None,
        max_detections: Optional[int] = None,
        max_candidates: Optional[int] = None,
        disable_active_learning: Optional[bool] = None,
        active_learning_target_dataset: Optional[str] = None,
    ) -> List[dict]: ...

    def run_oriented_object_detection(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        confidence: float = 0.5,
        max_detections: int = 300,
        class_filter: Optional[List[str]] = None,
    ) -> List[dict]: ...

    def run_classification(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        confidence: Optional[Union[float, str]] = None,
        disable_active_learning: Optional[bool] = None,
        active_learning_target_dataset: Optional[str] = None,
        inference_kwargs: Optional[Dict[str, Any]] = None,
        include_anomaly_map: bool = False,
    ) -> List[dict]: ...

    def run_image_embeddings(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        output_type: str = "feature_vector",
    ) -> dict: ...

    def run_tensor_image_embeddings(
        self,
        model_id: str,
        images: List[Any],
        *,
        input_color_format: str,
        api_key: Optional[str] = None,
        output_type: str = "feature_vector",
    ) -> dict:
        """Generate embeddings without serializing model inputs or outputs.

        Args:
            model_id: Previously registered classification model version.
            images: Materialized CHW RGB tensors or HWC BGR NumPy images.
            input_color_format: Color ordering of the supplied images.
            api_key: Credential used to register the model.
            output_type: Feature vector or pre-activation logits.

        Returns:
            Mapping with a batched tensor under ``embeddings`` and plain
            compatibility metadata under ``embedding_info``.
        """
        ...

    def run_keypoints_detection(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        class_agnostic_nms: Optional[bool] = None,
        class_filter: Optional[List[str]] = None,
        confidence: Optional[Union[float, str]] = None,
        iou_threshold: Optional[float] = None,
        max_detections: Optional[int] = None,
        max_candidates: Optional[int] = None,
        keypoint_confidence: Optional[float] = None,
        disable_active_learning: Optional[bool] = None,
        active_learning_target_dataset: Optional[str] = None,
    ) -> List[dict]: ...

    def run_semantic_segmentation(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        confidence: Union[float, str, None, _Unset] = UNSET,
        response_mask_format: str = "base64_png",
    ) -> List[dict]: ...

    def run_instance_segmentation(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        class_agnostic_nms: Optional[bool] = None,
        class_filter: Optional[List[str]] = None,
        confidence: Optional[Union[float, str]] = None,
        iou_threshold: Optional[float] = None,
        max_detections: Optional[int] = None,
        max_candidates: Optional[int] = None,
        mask_decode_mode: Optional[str] = None,
        tradeoff_factor: Optional[float] = None,
        response_mask_format: Union[str, None, _Unset] = UNSET,
        enforce_dense_masks_in_inference_models: Union[bool, None, _Unset] = UNSET,
        stream_pipeline_context_id: Union[str, None, _Unset] = UNSET,
        disable_active_learning: Optional[bool] = None,
        active_learning_target_dataset: Optional[str] = None,
        return_raw_responses: bool = False,
    ) -> Union[List[dict], InferenceResultsDC]: ...

    def run_lmm(
        self,
        model_id: str,
        image: Any,
        prompt: str,
        api_key: Optional[str] = None,
        enable_thinking: Union[bool, None, _Unset] = UNSET,
        max_new_tokens: Optional[int] = None,
    ) -> dict: ...

    def run_depth_estimation(self, model_id: str, image: Any) -> Any: ...

    def run_moondream2(
        self,
        model_id: str,
        image: Any,
        prompt: str,
        text: List[str],
        api_key: Optional[str] = None,
    ) -> dict: ...

    def run_clip_text_embedding(
        self,
        model_id: str,
        version_id: str,
        text: List[str],
        api_key: Optional[str] = None,
    ) -> List[List[float]]: ...

    def run_clip_image_embedding(
        self,
        model_id: str,
        version_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
    ) -> List[List[float]]: ...

    def run_clip_comparison(
        self,
        subject: Any,
        subject_type: str,
        prompt: Any,
        prompt_type: str,
        api_key: Optional[str] = None,
        version_id: Union[str, None, _Unset] = UNSET,
    ) -> dict: ...

    def run_perception_encoder_text_embedding(
        self,
        model_id: str,
        version_id: str,
        text: List[str],
        api_key: Optional[str] = None,
    ) -> List[List[float]]: ...

    def run_perception_encoder_image_embedding(
        self,
        model_id: str,
        version_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
    ) -> List[List[float]]: ...

    def run_doctr_ocr(
        self,
        model_id: str,
        image: Any,
        api_key: Optional[str] = None,
        generate_bounding_boxes: Union[bool, None, _Unset] = UNSET,
    ) -> dict: ...

    def run_easy_ocr(
        self,
        model_id: str,
        version_id: str,
        image: Any,
        api_key: Optional[str] = None,
        language_codes: Optional[List[str]] = None,
        quantize: Optional[bool] = None,
    ) -> dict: ...

    def run_pp_ocr(
        self,
        image: Any,
        api_key: Optional[str] = None,
        text_detection: Union[str, None, _Unset] = UNSET,
        text_recognition: Union[str, None, _Unset] = UNSET,
    ) -> dict: ...

    def run_fast_plate_ocr(
        self,
        model_id: str,
        images: List[Any],
        *,
        input_color_format: str,
        api_key: Optional[str] = None,
        return_region: bool = False,
        return_confidence: bool = False,
        remove_pad_char: bool = True,
    ) -> List[dict]:
        """Read license plate crops with a registered FastPlateOCR model.

        Args:
            model_id: Previously registered FastPlateOCR model id.
            images: Materialized CHW RGB tensors or HWC BGR NumPy crops.
            input_color_format: Color ordering of the supplied images.
            api_key: Credential used to register the model.
            return_region: Ask the model for the predicted plate region.
            return_confidence: Ask for per-slot character probabilities, and
                the region probability when the region is requested.
            remove_pad_char: Strip trailing padding characters from the text.

        Returns:
            One dict per crop, in input order, with ``result``, ``char_probs``,
            ``region`` and ``region_prob``; unrequested fields are ``None``.
        """
        ...

    def run_owlv2_text(
        self,
        model_id: str,
        images: List[Any],
        text_prompts: List[str],
        confidence: float,
        api_key: Optional[str] = None,
    ) -> List[dict]: ...

    def run_yolo_world(
        self,
        model_id: str,
        version_id: str,
        image: Any,
        text: List[str],
        api_key: Optional[str] = None,
        confidence: Optional[Union[float, str]] = None,
    ) -> dict: ...

    def run_sam2_segmentation(
        self,
        model_id: str,
        image: Any,
        prompts: List[dict],
        api_key: Optional[str] = None,
        version_id: Union[str, None, _Unset] = UNSET,
        request_model_id: Union[str, None, _Unset] = UNSET,
        multimask_output: Union[bool, None, _Unset] = UNSET,
        threshold: Union[float, None, _Unset] = UNSET,
        format: Union[str, None, _Unset] = UNSET,
    ) -> List[Any]: ...

    def run_sam3_segmentation(
        self,
        model_id: str,
        image: Any,
        prompts: List[dict],
        api_key: Optional[str] = None,
        output_prob_thresh: Union[float, None, _Unset] = UNSET,
        nms_iou_threshold: Union[float, None, _Unset] = UNSET,
        format: Union[str, None, _Unset] = UNSET,
    ) -> List[Any]: ...

    def run_sam3_3d_objects(
        self,
        model_id: str,
        image: Any,
        mask_input: Any,
        api_key: Optional[str] = None,
    ) -> Any: ...

    def run_tensor_native_inference(self, model_id: str, **kwargs: Any) -> Any: ...

    def get_class_names(self, model_id: str) -> List[str]: ...

    def get_keypoints_classes(self, model_id: str) -> List[List[str]]: ...

    def model_supports_stream_pipeline(self, model_id: str) -> bool: ...

    def get_model_pipeline_depth(self, model_id: str) -> int: ...

    def flush_model_stream_pipeline(self, model_id: str) -> Optional[List[Any]]: ...

    def shutdown_model_stream_pipeline(self, model_id: str) -> None: ...

    def __contains__(self, model_id: str) -> bool: ...


# The `endpoint_type` value every core-model block registers with. It is the
# string form of `inference.core.roboflow_api.ModelEndpointType.CORE_MODEL`;
# importing that enum here would pull the Roboflow API client into every model
# block. `ModelManager.add_model` forwards it untouched and the two server
# functions that read it - `roboflow_api.get_roboflow_model_data` and
# `registries.roboflow._check_if_api_key_has_access_to_model` - coerce it back
# into the enum. All 37 uses inside Workflows were CORE_MODEL.
CORE_MODEL_ENDPOINT_TYPE: str = "core_model"
