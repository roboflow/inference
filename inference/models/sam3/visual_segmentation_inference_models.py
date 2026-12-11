import copy
from io import BytesIO
from time import perf_counter
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import torch
from pycocotools import mask as mask_utils

from inference.core.entities.requests.inference import InferenceRequestImage
from inference.core.entities.requests.sam2 import (
    Sam2EmbeddingRequest,
    Sam2InferenceRequest,
    Sam2PromptSet,
    Sam2SegmentationRequest,
)
from inference.core.entities.responses.sam2 import (
    Sam2EmbeddingResponse,
    Sam2SegmentationPrediction,
    Sam2SegmentationResponse,
)
from inference.core.env import (
    ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
    ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
    API_KEY,
    DEVICE,
    DISABLE_SAM3_LOGITS_CACHE,
    DISABLED_INFERENCE_MODELS_BACKENDS,
    SAM3_INTERACTIVE_CACHE_SEND_TO_CPU,
    SAM3_MAX_EMBEDDING_CACHE_SIZE,
    SAM3_MAX_LOGITS_CACHE_SIZE,
    VALID_INFERENCE_MODELS_BACKENDS,
)
from inference.core.managers.sam3_metrics import (
    record_sam3_visual_segment_embedding_cache_outcome,
)
from inference.core.models.auto_model import AutoModel
from inference.core.models.base import Model
from inference.core.roboflow_api import get_extra_weights_provider_headers
from inference.core.utils.image_utils import load_image_rgb
from inference.core.utils.postprocess import masks2multipoly
from inference.usage_tracking.collector import usage_collector
from inference.usage_tracking.decorator_helpers import (
    record_fixed_model_input_for_request,
)
from inference_models.errors import ModelInputError
from inference_models.models.sam3.cache import (
    Sam3ImageEmbeddingsInMemoryCache,
    Sam3LowResolutionMasksInMemoryCache,
)
from inference_models.models.sam3.entities import SAM3ImageEmbeddings, SAM3Prediction
from inference_models.models.sam3.sam3_torch import SAM3Torch

if DEVICE is None:
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

MASK_THRESHOLD = 0.0


class InferenceModelsSAM3InteractiveAdapter(Model):
    """Adapter wrapping inference_models SAM3Torch for SAM-style interactive segmentation.

    Replaces inference.models.sam3.visual_segmentation.Sam3ForInteractiveImageSegmentation.
    Handles Sam2EmbeddingRequest / Sam2SegmentationRequest with point/box prompts via
    SAM3Torch.embed_images and SAM3Torch.segment_with_visual_prompts (sharing Sam2 request/response
    schemas, as the legacy class did).
    """

    def __init__(
        self,
        *args,
        model_id: str = "sam3/sam3_final",
        api_key: Optional[str] = None,
        low_res_logits_cache_size: int = SAM3_MAX_LOGITS_CACHE_SIZE,
        embedding_cache_size: int = SAM3_MAX_EMBEDDING_CACHE_SIZE,
        **kwargs,
    ):
        super().__init__()
        self.metrics = {"num_inferences": 0, "avg_inference_time": 0.0}
        self.api_key = api_key if api_key else API_KEY
        self.task_type = "unsupervised-segmentation"

        sam3_image_embeddings_cache = Sam3ImageEmbeddingsInMemoryCache.init(
            size_limit=embedding_cache_size,
            send_to_cpu=SAM3_INTERACTIVE_CACHE_SEND_TO_CPU,
        )
        sam3_low_resolution_masks_cache = Sam3LowResolutionMasksInMemoryCache.init(
            size_limit=low_res_logits_cache_size,
            send_to_cpu=SAM3_INTERACTIVE_CACHE_SEND_TO_CPU,
        )
        extra_weights_provider_headers = get_extra_weights_provider_headers(
            countinference=kwargs.get("countinference"),
            service_secret=kwargs.get("service_secret"),
        )
        backend = list(
            VALID_INFERENCE_MODELS_BACKENDS.difference(
                DISABLED_INFERENCE_MODELS_BACKENDS
            )
        )
        self._model: SAM3Torch = AutoModel.from_pretrained(
            model_id_or_path=model_id,
            api_key=self.api_key,
            allow_untrusted_packages=ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES,
            allow_direct_local_storage_loading=ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES,
            sam3_image_embeddings_cache=sam3_image_embeddings_cache,
            sam3_low_resolution_masks_cache=sam3_low_resolution_masks_cache,
            sam3_allow_client_generated_hash_ids=True,
            weights_provider_extra_headers=extra_weights_provider_headers,
            backend=backend,
            **kwargs,
        )
        self.image_size = int(
            getattr(self._model, "image_size", None)
            or getattr(self._model, "_image_size", None)
            or 1008
        )

    def run_tensor_native_inference(
        self, action: Literal["embed", "segment"], **kwargs
    ) -> List[Union[SAM3ImageEmbeddings, SAM3Prediction]]:
        if action == "embed":
            return self._model.embed_images(**kwargs)
        return self._model.segment_with_visual_prompts(**kwargs)

    @usage_collector("model")
    def infer_from_request(self, request: Sam2InferenceRequest):
        record_fixed_model_input_for_request(self, request)
        t1 = perf_counter()
        if isinstance(request, Sam2EmbeddingRequest):
            _, _, image_id = self.embed_image(**request.dict())
            response = Sam2EmbeddingResponse(
                time=perf_counter() - t1, image_id=image_id
            )
            self._attach_resolved_model_metadata(response)
            return response
        if isinstance(request, Sam2SegmentationRequest):
            masks, scores, low_res_logits = self.segment_image(**request.dict())
            if request.format == "json" or request.format == "polygon":
                response = _build_polygon_response(
                    masks=masks,
                    scores=scores,
                    inference_start_timestamp=t1,
                )
            elif request.format == "rle":
                response = _build_rle_response(
                    masks=masks,
                    scores=scores,
                    inference_start_timestamp=t1,
                )
            elif request.format == "binary":
                buf = BytesIO()
                np.savez_compressed(buf, masks=masks, low_res_masks=low_res_logits)
                buf.seek(0)
                return buf.getvalue()
            else:
                raise ValueError(f"Invalid format {request.format}")
            self._attach_resolved_model_metadata(response)
            return response
        raise ValueError(f"Invalid request type {type(request)}")

    def preproc_image(self, image: InferenceRequestImage):
        if image is not None:
            return load_image_rgb(image)
        return None

    def embed_image(
        self,
        image: Optional[InferenceRequestImage],
        image_id: Optional[str] = None,
        **kwargs,
    ):
        loaded_image = self.preproc_image(image)
        if loaded_image is None:
            raise ModelInputError(
                message="Image must be provided to handle this request."
            )
        embeddings = self._model.embed_images(
            images=loaded_image, image_hashes=image_id, **kwargs
        )[0]
        # The interactive backend stores opaque processor state, not array embeddings.
        # Preserve the legacy public shape: dict of "image_embed" / "high_res_feats".
        embedding_dict = {
            "image_embed": None,
            "high_res_feats": None,
            "state": embeddings.embeddings,
        }
        return embedding_dict, embeddings.image_size_hw, embeddings.image_hash

    def segment_image(
        self,
        image: Optional[InferenceRequestImage],
        image_id: Optional[str] = None,
        prompts: Optional[Union[Sam2PromptSet, dict]] = None,
        multimask_output: Optional[bool] = True,
        mask_input: Optional[Union[np.ndarray, List[List[List[float]]]]] = None,
        save_logits_to_cache: bool = False,
        load_logits_from_cache: bool = False,
        **kwargs,
    ):
        load_logits_from_cache = (
            load_logits_from_cache and not DISABLE_SAM3_LOGITS_CACHE
        )
        save_logits_to_cache = save_logits_to_cache and not DISABLE_SAM3_LOGITS_CACHE

        if prompts is not None:
            if isinstance(prompts, dict):
                prompts = Sam2PromptSet(**prompts)
        else:
            prompts = Sam2PromptSet()
        args = prompts.to_sam2_inputs()
        args = _pad_points(args)
        if args["point_coords"] is not None:
            args["point_coords"] = np.array(args["point_coords"])
        if args["point_labels"] is not None:
            args["point_labels"] = np.array(args["point_labels"])
        if args["box"] is not None:
            args["box"] = np.array(args["box"])
        if mask_input is not None and isinstance(mask_input, list):
            mask_input = np.array(mask_input)

        segment_kwargs = dict(
            point_coordinates=args["point_coords"],
            point_labels=args["point_labels"],
            boxes=args["box"],
            mask_input=mask_input,
            multi_mask_output=multimask_output,
            return_logits=True,
            load_from_mask_input_cache=load_logits_from_cache,
            save_to_mask_input_cache=save_logits_to_cache,
            use_embeddings_cache=True,
        )

        prediction = None
        if image_id is not None:
            # Fast path: skip image decode/preproc when embeddings are already cached.
            # NOTE: match the cache-miss message so other ModelInputErrors (bad prompt
            # shape, invalid hash usage) propagate instead of silently re-decoding.
            try:
                prediction = self._model.segment_with_visual_prompts(
                    images=None, image_hashes=image_id, **segment_kwargs
                )[0]
            except ModelInputError as error:
                if "no embeddings were found in the cache" not in str(error):
                    raise
                record_sam3_visual_segment_embedding_cache_outcome("miss")
                prediction = None
            else:
                record_sam3_visual_segment_embedding_cache_outcome("hit")
        else:
            record_sam3_visual_segment_embedding_cache_outcome("not_attempted")
        if prediction is None:
            loaded_image = self.preproc_image(image)
            prediction = self._model.segment_with_visual_prompts(
                images=loaded_image, image_hashes=image_id, **segment_kwargs
            )[0]
        # SAM3Torch already selects the most confident of the multimask proposals
        # for each prompt, so masks/scores/logits arrive with exactly one entry
        # per prompt. Reducing again here would collapse a multi-prompt request
        # into a single prediction.
        return (
            prediction.masks.cpu().numpy(),
            prediction.scores.cpu().numpy(),
            prediction.logits.cpu().numpy(),
        )


def _pad_points(args: Dict[str, Any]) -> Dict[str, Any]:
    args = copy.deepcopy(args)
    if args["point_coords"] is not None:
        max_len = max(max(len(prompt) for prompt in args["point_coords"]), 1)
        for prompt in args["point_coords"]:
            for _ in range(max_len - len(prompt)):
                prompt.append([0, 0])
        for label in args["point_labels"]:
            for _ in range(max_len - len(label)):
                label.append(-1)
    else:
        if args["point_labels"] is not None:
            raise ValueError(
                "Can't have point labels without corresponding point coordinates"
            )
    return args


def _build_polygon_response(
    masks: np.ndarray,
    scores: np.ndarray,
    inference_start_timestamp: float,
) -> Sam2SegmentationResponse:
    predictions: List[Sam2SegmentationPrediction] = []
    polygons = masks2multipoly(masks >= MASK_THRESHOLD)
    for poly, score in zip(polygons, scores):
        predictions.append(
            Sam2SegmentationPrediction(
                masks=[m.tolist() for m in poly],
                confidence=float(score),
                format="polygon",
            )
        )
    return Sam2SegmentationResponse(
        time=perf_counter() - inference_start_timestamp,
        predictions=predictions,
    )


def _build_rle_response(
    masks: np.ndarray,
    scores: np.ndarray,
    inference_start_timestamp: float,
) -> Sam2SegmentationResponse:
    predictions: List[Sam2SegmentationPrediction] = []
    for mask, score in zip(masks, scores):
        mb = (mask >= MASK_THRESHOLD).astype(np.uint8)
        rle = mask_utils.encode(np.asfortranarray(mb))
        rle["counts"] = rle["counts"].decode("utf-8")
        predictions.append(
            Sam2SegmentationPrediction(masks=rle, confidence=float(score), format="rle")
        )
    return Sam2SegmentationResponse(
        time=perf_counter() - inference_start_timestamp,
        predictions=predictions,
    )
