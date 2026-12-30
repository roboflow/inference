"""Server-side implementation of the Workflows `ModelsProvider` port.

Workflow blocks describe an inference call with plain arguments; this adapter
turns those into the server's pydantic request objects and runs them through
`ModelManager`, so `inference.core.workflows` never imports
`inference.core.entities`. Every `run_*` method reproduces, argument for
argument, the request a block used to build inline - see
`tests/inference/unit_tests/core/interfaces/test_workflows_models_provider.py`,
which pins each one against the pydantic class.

MODEL REGISTRATION IS NOT DONE HERE, with two exceptions. `add_model` /
`load_core_model` stay in the blocks: `core_steps/models/roboflow/
instance_segmentation/v3.py` registers the model, then reads its pipeline depth
to decide whether to queue a stream frame context, and only then infers.
Registering inside the inference call would make that check report "no
pipeline" on a cold model and the first delayed response would find no pending
context. The exceptions are `run_clip_comparison` and `run_pp_ocr`, whose core
model id exists only on the validated request; they register in the position
the blocks used (build -> register -> infer).

Bound at the four composition roots as
`init_parameters["workflows_core.model_manager"]`, and installed by
`bind_model_manager_to_workflows` when a raw `ModelManager` is handed to
`ExecutionEngine.init` (the permanent raw-manager compatibility path).

Phase 12 note: a second implementation backed by `inference_sdk`
(`InferenceHTTPClientModelsProvider`) would satisfy the same port for REMOTE
step execution. Keep the argument names aligned with
`inference_sdk.http.entities.InferenceConfiguration`.
"""

from typing import Any, Dict, List, Optional, Union

from inference.core.entities.requests.clip import (
    ClipCompareRequest,
    ClipImageEmbeddingRequest,
    ClipTextEmbeddingRequest,
)
from inference.core.entities.requests.doctr import DoctrOCRInferenceRequest
from inference.core.entities.requests.easy_ocr import EasyOCRInferenceRequest
from inference.core.entities.requests.embeddings import ImageEmbeddingRequest
from inference.core.entities.requests.inference import (
    ClassificationInferenceRequest,
    DepthEstimationRequest,
    InstanceSegmentationInferenceRequest,
    KeypointsDetectionInferenceRequest,
    LMMInferenceRequest,
    ObjectDetectionInferenceRequest,
    OrientedObjectDetectionInferenceRequest,
    SemanticSegmentationInferenceRequest,
)
from inference.core.entities.requests.moondream2 import Moondream2InferenceRequest
from inference.core.entities.requests.owlv2 import OwlV2TextInferenceRequest
from inference.core.entities.requests.perception_encoder import (
    PerceptionEncoderImageEmbeddingRequest,
    PerceptionEncoderTextEmbeddingRequest,
)
from inference.core.entities.requests.pp_ocr import PPOCRInferenceRequest
from inference.core.entities.requests.sam2 import (
    Box,
    Point,
    Sam2Prompt,
    Sam2PromptSet,
    Sam2SegmentationRequest,
)
from inference.core.entities.requests.sam3 import Sam3Prompt, Sam3SegmentationRequest
from inference.core.entities.requests.sam3_3d import Sam3_3D_Objects_InferenceRequest
from inference.core.entities.requests.yolo_world import YOLOWorldInferenceRequest
from inference.core.managers.base import ModelManager
from inference.core.models.embeddings import IMAGE_EMBEDDINGS, model_cache_key
from inference.core.roboflow_api import ModelEndpointType
from inference.core.workflows.prototypes.models_provider import (
    UNSET,
    InferenceResultsDC,
    _Unset,
)
from inference.usage_tracking.collector import usage_collector

_WORKFLOW_SOURCE = "workflow-execution"


def _passed(**arguments: Any) -> Dict[str, Any]:
    """The request keywords the caller actually passed: drops UNSET, keeps None."""
    return {
        name: value
        for name, value in arguments.items()
        if not isinstance(value, _Unset)
    }


class ModelManagerModelsProvider:
    """Implements `inference.core.workflows.prototypes.models_provider.ModelsProvider`."""

    def __init__(self, model_manager: ModelManager):
        self._model_manager = model_manager

    # -- forwarded members -------------------------------------------------

    @property
    def content_addressed_artifact_cache(self) -> Any:
        return self._model_manager.content_addressed_artifact_cache

    def add_model(
        self,
        model_id: str,
        api_key: str,
        model_id_alias: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        # Forwarded as the block made the call (keywords, no synthesised
        # `model_id_alias=None`), so a class-level test patch on
        # `ModelManager.add_model` observes the same call it observes today.
        if model_id_alias is not None:
            kwargs["model_id_alias"] = model_id_alias
        return self._model_manager.add_model(
            model_id=model_id, api_key=api_key, **kwargs
        )

    def infer_from_request_sync(
        self, model_id: str, request: Any, **kwargs: Any
    ) -> Any:
        return self._model_manager.infer_from_request_sync(
            model_id=model_id, request=request, **kwargs
        )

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
    ) -> List[dict]:
        request = ObjectDetectionInferenceRequest(
            api_key=api_key,
            model_id=model_id,
            image=images,
            disable_active_learning=disable_active_learning,
            active_learning_target_dataset=active_learning_target_dataset,
            class_agnostic_nms=class_agnostic_nms,
            class_filter=class_filter,
            confidence=confidence,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            max_candidates=max_candidates,
            source=_WORKFLOW_SOURCE,
        )
        return self._dump(self._infer(model_id=model_id, request=request))

    def run_oriented_object_detection(
        self,
        model_id,
        images,
        api_key=None,
        confidence=0.5,
        max_detections=300,
        class_filter=None,
    ):
        """Run native OBB inference for a Workflow model block.

        Args:
            model_id: Registered native model.
            images: Input images or crop references.
            api_key: Model access credential.
            confidence: Numeric class threshold.
            max_detections: Per-image detection cap.
            class_filter: Optional accepted names.

        Returns:
            Native response dictionaries.
        """
        request = OrientedObjectDetectionInferenceRequest(
            api_key=api_key,
            model_id=model_id,
            image=images,
            confidence=confidence,
            max_detections=max_detections,
            class_filter=class_filter,
            source=_WORKFLOW_SOURCE,
            disable_active_learning=True,
        )
        responses = self._dump(self._infer(model_id=model_id, request=request))
        return responses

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
    ) -> List[dict]:
        # Set only when asked, so the request a classification block builds is
        # field-for-field what it was before the anomaly block existed.
        anomaly_arguments = {"include_anomaly_map": True} if include_anomaly_map else {}
        request = ClassificationInferenceRequest(
            api_key=api_key,
            model_id=model_id,
            image=images,
            confidence=confidence,
            disable_active_learning=disable_active_learning,
            source=_WORKFLOW_SOURCE,
            active_learning_target_dataset=active_learning_target_dataset,
            **anomaly_arguments,
        )
        return self._dump(
            self._infer(model_id=model_id, request=request, **(inference_kwargs or {}))
        )

    def run_image_embeddings(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        output_type: str = "feature_vector",
    ) -> dict:
        request = ImageEmbeddingRequest(
            model_id=model_id,
            image=images,
            api_key=api_key,
            output_type=output_type,
            source=_WORKFLOW_SOURCE,
        )
        response = self._infer(
            model_id=model_cache_key(model_id, [IMAGE_EMBEDDINGS], output_type),
            request=request,
        )[0]
        return response.model_dump(exclude_none=True)

    def run_tensor_image_embeddings(
        self,
        model_id: str,
        images: List[Any],
        *,
        input_color_format: str,
        api_key: Optional[str] = None,
        output_type: str = "feature_vector",
    ) -> dict:
        """Execute a registered embedding model without HTTP response conversion.

        Args:
            model_id: Classification model version or alias.
            images: Tensor or NumPy images retained in their existing format.
            input_color_format: RGB for tensor images or BGR for NumPy images.
            api_key: Registration credential; registration precedes this call.
            output_type: Feature vector or pre-activation logits.

        Returns:
            Batched embedding tensor and compatibility metadata.
        """
        result = self._model_manager.run_tensor_native_embeddings(
            model_id=model_cache_key(model_id, [IMAGE_EMBEDDINGS], output_type),
            images=images,
            input_color_format=input_color_format,
            output_type=output_type,
        )

        return result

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
    ) -> List[dict]:
        request = KeypointsDetectionInferenceRequest(
            api_key=api_key,
            model_id=model_id,
            image=images,
            disable_active_learning=disable_active_learning,
            active_learning_target_dataset=active_learning_target_dataset,
            class_agnostic_nms=class_agnostic_nms,
            class_filter=class_filter,
            confidence=confidence,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            max_candidates=max_candidates,
            keypoint_confidence=keypoint_confidence,
            source=_WORKFLOW_SOURCE,
        )
        return self._dump(self._infer(model_id=model_id, request=request))

    def run_semantic_segmentation(
        self,
        model_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
        confidence: Union[float, str, None, _Unset] = UNSET,
        response_mask_format: str = "base64_png",
    ) -> List[dict]:
        # UNSET means "v1, which never sets confidence" -> omitted, so the
        # pydantic default applies. An explicit None means "v2 resolved its
        # manifest to None" -> forwarded, so the ValidationError it raises today
        # still happens. Collapsing the two would be a silent behaviour change.
        request = SemanticSegmentationInferenceRequest(
            api_key=api_key,
            model_id=model_id,
            image=images,
            response_mask_format=response_mask_format,
            source=_WORKFLOW_SOURCE,
            **_passed(confidence=confidence),
        )
        return self._dump(self._infer(model_id=model_id, request=request))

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
    ) -> Union[List[dict], InferenceResultsDC]:
        # The three UNSET-defaulted fields are each set by only some of the
        # four block versions. Whatever a version passes - None included - is
        # forwarded (v1/v2/v3 pass enforce_dense_masks_in_inference_models even
        # when a selector resolved it to None, and the request stored that
        # None); what it does not pass is left to the pydantic default.
        request = InstanceSegmentationInferenceRequest(
            api_key=api_key,
            model_id=model_id,
            image=images,
            disable_active_learning=disable_active_learning,
            active_learning_target_dataset=active_learning_target_dataset,
            class_agnostic_nms=class_agnostic_nms,
            class_filter=class_filter,
            confidence=confidence,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            max_candidates=max_candidates,
            mask_decode_mode=mask_decode_mode,
            tradeoff_factor=tradeoff_factor,
            source=_WORKFLOW_SOURCE,
            **_passed(
                response_mask_format=response_mask_format,
                enforce_dense_masks_in_inference_models=enforce_dense_masks_in_inference_models,
                stream_pipeline_context_id=stream_pipeline_context_id,
            ),
        )
        responses = self._infer(model_id=model_id, request=request)
        if return_raw_responses:
            return InferenceResultsDC(predictions=[], raw_responses=responses)
        return self._dump(responses)

    def run_lmm(
        self,
        model_id: str,
        image: Any,
        prompt: str,
        api_key: Optional[str] = None,
        enable_thinking: Union[bool, None, _Unset] = UNSET,
        max_new_tokens: Optional[int] = None,
    ) -> dict:
        kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "model_id": model_id,
            "image": image,
            "source": _WORKFLOW_SOURCE,
            "prompt": prompt,
            # Forwarded exactly as the block passed it (five blocks do; the
            # request field is a non-optional bool, so a None keeps raising).
            **_passed(enable_thinking=enable_thinking),
        }
        # The blocks only ever added max_new_tokens to the request when it was
        # not None (`if max_new_tokens is not None: request_kwargs[...] = ...`);
        # mirror that, so the pydantic default applies otherwise.
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens
        request = LMMInferenceRequest(**kwargs)
        return self._dump(self._infer(model_id=model_id, request=request))[0]

    def run_depth_estimation(self, model_id: str, image: Any) -> Any:
        request = DepthEstimationRequest(image=image)
        return self._infer(model_id=model_id, request=request)[0].response

    def run_moondream2(
        self,
        model_id: str,
        image: Any,
        prompt: str,
        text: List[str],
        api_key: Optional[str] = None,
    ) -> dict:
        # `text` is a required list on the request; the block passes `[]`.
        request = Moondream2InferenceRequest(
            api_key=api_key,
            model_id=model_id,
            image=image,
            text=text,
            prompt=prompt,
        )
        return self._dump(self._infer(model_id=model_id, request=request))[0]

    def run_clip_text_embedding(
        self,
        model_id: str,
        version_id: str,
        text: List[str],
        api_key: Optional[str] = None,
    ) -> List[List[float]]:
        request = ClipTextEmbeddingRequest(
            clip_version_id=version_id, text=text, api_key=api_key
        )
        return self._infer(model_id=model_id, request=request)[0].embeddings

    def run_clip_image_embedding(
        self,
        model_id: str,
        version_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
    ) -> List[List[float]]:
        request = ClipImageEmbeddingRequest(
            clip_version_id=version_id, image=images, api_key=api_key
        )
        return self._infer(model_id=model_id, request=request)[0].embeddings

    def run_clip_comparison(
        self,
        subject: Any,
        subject_type: str,
        prompt: Any,
        prompt_type: str,
        api_key: Optional[str] = None,
        version_id: Union[str, None, _Unset] = UNSET,
    ) -> dict:
        # v1 never sets the version (UNSET -> the pydantic default,
        # env.CLIP_VERSION_ID); v2 passes its `version` local, forwarded as is -
        # a None stays None, and the id below is then "clip/None", exactly what
        # `load_core_model` derived from the validated request before.
        request = ClipCompareRequest(
            api_key=api_key,
            subject=subject,
            subject_type=subject_type,
            prompt=prompt,
            prompt_type=prompt_type,
            **_passed(clip_version_id=version_id),
        )
        # Registration in the same position the block used: build -> register ->
        # infer. The id is only knowable from the validated request when the
        # version came from the pydantic default (clip_comparison/v1.py).
        core_model_id = f"clip/{request.clip_version_id}"
        self._model_manager.add_model(
            core_model_id, api_key, endpoint_type=ModelEndpointType.CORE_MODEL
        )
        # The two clip_comparison blocks used the BARE `model_dump()`, not the
        # by_alias/exclude_none form - keep that, the output keys depend on it.
        return self._infer(model_id=core_model_id, request=request)[0].model_dump()

    def run_perception_encoder_text_embedding(
        self,
        model_id: str,
        version_id: str,
        text: List[str],
        api_key: Optional[str] = None,
    ) -> List[List[float]]:
        request = PerceptionEncoderTextEmbeddingRequest(
            perception_encoder_version_id=version_id, text=text, api_key=api_key
        )
        return self._infer(model_id=model_id, request=request)[0].embeddings

    def run_perception_encoder_image_embedding(
        self,
        model_id: str,
        version_id: str,
        images: List[Any],
        api_key: Optional[str] = None,
    ) -> List[List[float]]:
        request = PerceptionEncoderImageEmbeddingRequest(
            perception_encoder_version_id=version_id, image=images, api_key=api_key
        )
        return self._infer(model_id=model_id, request=request)[0].embeddings

    def run_doctr_ocr(
        self,
        model_id: str,
        image: Any,
        api_key: Optional[str] = None,
        generate_bounding_boxes: Union[bool, None, _Unset] = UNSET,
    ) -> dict:
        request = DoctrOCRInferenceRequest(
            image=image,
            api_key=api_key,
            **_passed(generate_bounding_boxes=generate_bounding_boxes),
        )
        return self._dump(self._infer(model_id=model_id, request=request))[0]

    def run_easy_ocr(
        self,
        model_id: str,
        version_id: str,
        image: Any,
        api_key: Optional[str] = None,
        language_codes: Optional[List[str]] = None,
        quantize: Optional[bool] = None,
    ) -> dict:
        request = EasyOCRInferenceRequest(
            easy_ocr_version_id=version_id,
            image=image,
            api_key=api_key,
            language_codes=language_codes,
            quantize=quantize,
        )
        return self._dump(self._infer(model_id=model_id, request=request))[0]

    def run_pp_ocr(
        self,
        image: Any,
        api_key: Optional[str] = None,
        text_detection: Union[str, None, _Unset] = UNSET,
        text_recognition: Union[str, None, _Unset] = UNSET,
    ) -> dict:
        # The request has its own "omitted" sentinel with different semantics
        # from None (requests/pp_ocr.py:13): omitted -> "small", None -> the
        # stage is disabled. Forward only what the caller actually passed.
        request = PPOCRInferenceRequest(
            image=image,
            api_key=api_key,
            **_passed(text_detection=text_detection, text_recognition=text_recognition),
        )
        # The validator derived `pp_ocr_version_id` from the normalised stages;
        # `load_core_model` read exactly that attribute before, so the id is
        # unchanged. Registration keeps its position: build -> register ->
        # infer.
        core_model_id = f"pp_ocr/{request.pp_ocr_version_id}"
        self._model_manager.add_model(
            core_model_id, api_key, endpoint_type=ModelEndpointType.CORE_MODEL
        )
        return self._dump(self._infer(model_id=core_model_id, request=request))[0]

    @usage_collector("model")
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
        """Read plate crops through the registered FastPlateOCR adapter.

        The native call skips the model's own usage decorator, so the batch is
        recorded here once: one model row, one frame per crop.

        Args:
            model_id: Previously registered FastPlateOCR model id.
            images: Tensor or NumPy crops retained in their existing format.
            input_color_format: RGB for tensor crops or BGR for NumPy crops.
            api_key: Registration credential; registration precedes this call.
            return_region: Ask the model for the predicted plate region.
            return_confidence: Ask for per-slot and region probabilities.
            remove_pad_char: Strip trailing padding characters from the text.

        Returns:
            One structured read per crop, in input order.
        """
        reads = self._model_manager.run_tensor_native_inference(
            model_id=model_id,
            images=images,
            input_color_format=input_color_format,
            return_region=return_region,
            return_confidence=return_confidence,
            remove_pad_char=remove_pad_char,
        )

        return reads

    def run_owlv2_text(
        self,
        model_id: str,
        images: List[Any],
        text_prompts: List[str],
        confidence: float,
        api_key: Optional[str] = None,
    ) -> List[dict]:
        request = OwlV2TextInferenceRequest(
            model_id=model_id,
            image=images,
            text=text_prompts,
            confidence=confidence,
            api_key=api_key,
            source=_WORKFLOW_SOURCE,
        )
        return self._dump(self._infer(model_id=model_id, request=request))

    def run_yolo_world(
        self,
        model_id: str,
        version_id: str,
        image: Any,
        text: List[str],
        api_key: Optional[str] = None,
        confidence: Optional[Union[float, str]] = None,
    ) -> dict:
        request = YOLOWorldInferenceRequest(
            image=image,
            yolo_world_version_id=version_id,
            confidence=confidence,
            text=text,
            api_key=api_key,
        )
        return self._dump(self._infer(model_id=model_id, request=request))[0]

    @staticmethod
    def _sam2_prompt_set(prompts: List[dict]) -> Sam2PromptSet:
        revived = []
        for prompt in prompts:
            if "box" not in prompt and "points" not in prompt:
                raise ValueError(
                    f"SAM2 prompt must carry 'box' or 'points'; got {sorted(prompt)}"
                )
            kwargs: Dict[str, Any] = {}
            if "box" in prompt:
                kwargs["box"] = Box(**prompt["box"])
            if "points" in prompt:
                kwargs["points"] = [Point(**point) for point in prompt["points"]]
            revived.append(Sam2Prompt(**kwargs))
        return Sam2PromptSet(prompts=revived)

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
    ) -> List[Any]:
        # segment_anything2/v1.py passes sam2_version_id, threshold and
        # multimask_output; segment_anything3_interactive/v1.py passes model_id
        # and multimask_output, plus format="rle" for RLE output. Each is
        # forwarded exactly as passed - None included: `multimask_output: bool`
        # rejects it, as it did inline.
        request = Sam2SegmentationRequest(
            image=image,
            api_key=api_key,
            source=_WORKFLOW_SOURCE,
            prompts=self._sam2_prompt_set(prompts),
            **_passed(
                sam2_version_id=version_id,
                model_id=request_model_id,
                multimask_output=multimask_output,
                threshold=threshold,
                format=format,
            ),
        )
        return self._infer(model_id=model_id, request=request)

    def run_sam3_segmentation(
        self,
        model_id: str,
        image: Any,
        prompts: List[dict],
        api_key: Optional[str] = None,
        output_prob_thresh: Union[float, None, _Unset] = UNSET,
        nms_iou_threshold: Union[float, None, _Unset] = UNSET,
        format: Union[str, None, _Unset] = UNSET,
    ) -> List[Any]:
        request = Sam3SegmentationRequest(
            api_key=api_key,
            model_id=model_id,
            image=image,
            prompts=[Sam3Prompt(**prompt) for prompt in prompts],
            **_passed(
                output_prob_thresh=output_prob_thresh,
                nms_iou_threshold=nms_iou_threshold,
                format=format,
            ),
        )
        return self._infer(model_id=model_id, request=request)

    def run_sam3_3d_objects(
        self,
        model_id: str,
        image: Any,
        mask_input: Any,
        api_key: Optional[str] = None,
    ) -> Any:
        request = Sam3_3D_Objects_InferenceRequest(
            image=image, mask_input=mask_input, api_key=api_key, model_id=model_id
        )
        return self._infer(model_id=model_id, request=request)[0]

    def run_tensor_native_inference(self, model_id: str, **kwargs: Any) -> Any:
        return self._model_manager.run_tensor_native_inference(
            model_id=model_id, **kwargs
        )

    def get_class_names(self, model_id: str) -> List[str]:
        return self._model_manager.get_class_names(model_id)

    def load_action_recognition_model(
        self, model_id: str, api_key: Optional[str] = None, **kwargs: Any
    ) -> Any:
        # Phase 9's loader (Task 9.9); the action block calls it with keywords.
        return self._model_manager.load_action_recognition_model(
            model_id=model_id, api_key=api_key, **kwargs
        )

    def get_keypoints_classes(self, model_id: str) -> List[List[str]]:
        return self._model_manager.get_keypoints_classes(model_id)

    def model_supports_stream_pipeline(self, model_id: str) -> bool:
        return self._model_manager.model_supports_stream_pipeline(model_id)

    def get_model_pipeline_depth(self, model_id: str) -> int:
        return self._model_manager.get_model_pipeline_depth(model_id)

    def flush_model_stream_pipeline(self, model_id: str) -> Optional[List[Any]]:
        return self._model_manager.flush_model_stream_pipeline(model_id)

    def shutdown_model_stream_pipeline(self, model_id: str) -> None:
        return self._model_manager.shutdown_model_stream_pipeline(model_id)

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._model_manager

    # -- shared helpers used by the run_* methods --------------------------

    def _infer(self, model_id: str, request: Any, **kwargs: Any) -> List[Any]:
        """Run one request and normalise the result to a list.

        `kwargs` are forwarded to `ModelManager.infer_from_request_sync`, which
        passes them on to `model_infer_sync` - two multi-label blocks send an
        extra `confidence` that way today.

        The caller has already registered `model_id` unless this adapter owns
        that registration (`run_clip_comparison`, `run_pp_ocr`).
        """
        responses = self._model_manager.infer_from_request_sync(
            model_id=model_id, request=request, **kwargs
        )
        if not isinstance(responses, list):
            responses = [responses]
        return responses

    @staticmethod
    def _dump(responses: List[Any]) -> List[dict]:
        """The dict form every block's `_post_process_result` consumes.

        Identical to the `e.model_dump(by_alias=True, exclude_none=True)` the
        blocks ran inline, with the `to_dict()` fast path the rfdetr adapter's
        dataclass responses expose (see
        `inference/core/entities/responses/inference.py`).
        """
        return [
            (
                response.to_dict()
                if callable(getattr(response, "to_dict", None))
                else response.model_dump(by_alias=True, exclude_none=True)
            )
            for response in responses
        ]


def bind_model_manager_to_workflows(
    *,
    model_manager: ModelManager,
    init_parameters: Dict[str, Any],
    step_error_handler: Any,
) -> Any:
    """Install the server's `workflows_core.*` bindings for a raw ModelManager.

    Invoked from `ModelManager.__workflows_bind__` on the engine's PRIVATE
    `init_parameters` copy and returns the effective `step_error_handler`.

    Contract:
    * `workflows_core.model_manager` is always overwritten with a fresh
      `ModelManagerModelsProvider`; the returned provider has no
      `__workflows_bind__`, so reusing this manager across engines cannot
      double-wrap it.
    * A bare `model_manager` is left untouched (it may belong to a plugin).
    * `install_workflows_platform_bindings` / `setdefault`-style fills only
      keys the caller did not set, preserving explicit and dynamic-block
      overrides.
    * A bare `execution_observer` is respected: only when NEITHER the
      namespaced key NOR the bare name is set do we install the usage-tracking
      observer, so `_resolve_execution_observer` still sees the caller's bare
      binding.
    * `workflows_core.configuration` is validated (when the caller supplied
      one) BEFORE `bind_image_codec` touches the process-global codec
      registry, so a mismatched configuration cannot leave a partially
      installed codec behind. Bare / plugin-namespaced `configuration` is not
      the core configuration and is deliberately left untouched.
    * Step-error handler: `OMITTED_STEP_ERROR_HANDLER` resolves to the
      server default; a known name resolves through `SERVER_STEP_ERROR_HANDLERS`;
      any other string, callable or explicit `None` retains its identity.
    """
    from inference.core.interfaces.roboflow_platform_client import (
        install_workflows_platform_bindings,
    )
    from inference.core.interfaces.workflows_configuration import (
        server_workflows_configuration,
    )
    from inference.core.interfaces.workflows_execution_observer import (
        UsageTrackingExecutionObserver,
    )
    from inference.core.interfaces.workflows_image_codec import bind_image_codec
    from inference.core.interfaces.workflows_step_error_handlers import (
        SERVER_STEP_ERROR_HANDLERS,
        resolve_step_error_handler,
    )
    from inference.core.workflows.configuration import (
        ensure_process_configuration_matches,
    )
    from inference.core.workflows.execution_engine.v1.core import (
        OMITTED_STEP_ERROR_HANDLER,
    )

    init_parameters["workflows_core.model_manager"] = ModelManagerModelsProvider(
        model_manager
    )
    install_workflows_platform_bindings(init_parameters)
    # Validate the caller's configuration BEFORE touching the process-wide
    # codec registry: `bind_image_codec` calls `set_image_codec`, and a
    # subsequent configuration mismatch would leave the codec installed.
    # V1.init still runs its own post-hook validation so an arbitrary host
    # hook cannot bypass the assertion.
    if "workflows_core.configuration" in init_parameters:
        ensure_process_configuration_matches(
            init_parameters["workflows_core.configuration"]
        )
    bind_image_codec(init_parameters)
    if (
        "workflows_core.execution_observer" not in init_parameters
        and "execution_observer" not in init_parameters
    ):
        init_parameters["workflows_core.execution_observer"] = (
            UsageTrackingExecutionObserver()
        )
    init_parameters.setdefault(
        "workflows_core.configuration", server_workflows_configuration()
    )
    if step_error_handler is OMITTED_STEP_ERROR_HANDLER:
        return resolve_step_error_handler()
    if isinstance(step_error_handler, str):
        return SERVER_STEP_ERROR_HANDLERS.get(step_error_handler, step_error_handler)
    return step_error_handler
