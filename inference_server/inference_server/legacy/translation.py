from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import logging
import uuid
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel

from inference_model_manager.hash_namespacing import (
    namespace_client_hash_id,
    strip_tenant_namespace,
)
from inference_model_manager.registry_defaults import IMAGE_EMBEDDINGS_WITH_INFO_ACTION
from inference_models.errors import ModelInputError
from inference_server import configuration
from inference_server.legacy.bridge import Route, registry_id_for
from inference_server.legacy.entities import (
    AnomalyDetectionResponse,
    ClassificationInferenceResponse,
    ClipCompareResponse,
    ClipEmbeddingResponse,
    EmbeddingInfo,
    ImageEmbeddingResponse,
    InferenceResponseImage,
    InstanceSegmentationInferenceResponse,
    InstanceSegmentationPrediction,
    InstanceSegmentationRLEPrediction,
    Keypoint,
    KeypointsDetectionInferenceResponse,
    KeypointsPrediction,
    LMMInferenceResponse,
    MaskCoordinateMetadata,
    MultiLabelClassificationInferenceResponse,
    ObjectDetectionInferenceResponse,
    ObjectDetectionPrediction,
    OCRInferenceResponse,
    OrientedObjectDetectionInferenceResponse,
    OrientedObjectDetectionPrediction,
    OwlV2TextInferenceRequest,
    PerceptionEncoderCompareResponse,
    PerceptionEncoderEmbeddingResponse,
    PerceptionEncoderTextEmbeddingRequest,
    Sam2EmbeddingResponse,
    Sam2SegmentationPrediction,
    Sam2SegmentationResponse,
    Sam3EmbeddingResponse,
    Sam3PromptEcho,
    Sam3PromptResult,
    Sam3SegmentationPrediction,
    Sam3SegmentationResponse,
    SamEmbeddingRequest,
    SamEmbeddingResponse,
    SamSegmentationResponse,
    SemanticSegmentationInferenceResponse,
    SemanticSegmentationPrediction,
)
from inference_server.legacy.errors import LegacyHTTPError

logger = logging.getLogger(__name__)

_DISABLE_PREPROC_FIELDS = (
    "disable_preproc_contrast",
    "disable_preproc_grayscale",
    "disable_preproc_static_crop",
)
_IGNORED_DETECTION_OPTIONS = (
    ("mask_decode_mode", "accurate"),
    ("tradeoff_factor", 0.0),
    ("max_candidates", 3000),
    ("fix_batch_size", False),
)
_MASK_DECODE_MODES = ("accurate", "fast", "tradeoff")
_MASK_DECODE_MODE_TO_RESOLUTION_FACTOR = {"accurate": 1.0, "fast": 0.0}
INVALID_MASK_DECODE_ARGUMENT_MESSAGE = (
    "Invalid mask decode argument sent. tradeoff_factor must be in [0.0, 1.0], "
    "mask_decode_mode: must be one of ['accurate', 'fast', 'tradeoff']"
)
_CONFIDENCE_ONLY_TASK_TYPES = frozenset(
    [
        "classification",
        "multi-label-classification",
        "semantic-segmentation",
    ]
)
PRETRAINED_IMAGE_EMBEDDING_TASK_TYPE = "embedding"
IMAGE_EMBEDDING_TASK_TYPES = frozenset(
    [
        "classification",
        "multi-label-classification",
        PRETRAINED_IMAGE_EMBEDDING_TASK_TYPE,
    ]
)
IMAGE_EMBEDDING_OVERRIDE_FIELDS = (
    "disable_preproc_auto_orient",
    *_DISABLE_PREPROC_FIELDS,
)
FEATURE_VECTOR_OUTPUT_TYPE = "feature_vector"
_CLASSIFIER_PREPROCESSING_KEYS = ("image_pre_processing", "network_input")


class TextImageEmbeddings(NamedTuple):
    """How legacy serves ``/infer/embeddings`` for a text-image model.

    ``flags`` are the configuration flags legacy registers the model under:
    with any of them off, legacy has no class for the model. ``action`` is the
    model manager action that returns the image embeddings with the
    description of their space, or None when the model has none.
    """

    flags: Tuple[str, ...]
    action: Optional[str]


# Text-image models legacy hands to their own adapter on /infer/embeddings
# (GENERIC_MODELS), keyed by the dataset part of the registry id. They load as
# their plain registration: AutoModel grants the image-embeddings capability
# only to classifiers and pretrained backbones. Perception Encoder has no
# image-embeddings entry point, so legacy refuses it before loading.
_TEXT_IMAGE_EMBEDDINGS = {
    "clip": TextImageEmbeddings(
        flags=("CORE_MODELS_ENABLED", "CORE_MODEL_CLIP_ENABLED"),
        action=IMAGE_EMBEDDINGS_WITH_INFO_ACTION,
    ),
    "perception-encoder": TextImageEmbeddings(
        flags=("CORE_MODEL_PE_ENABLED",), action=None
    ),
}


def text_image_embeddings_for(model_id: str) -> Optional[TextImageEmbeddings]:
    """Look up how legacy serves image embeddings of a text-image model.

    Args:
        model_id: Model id as requested, alias included.

    Returns:
        The flags and action of a CLIP or Perception Encoder model; None for
        any other model, which embeds through the image-embeddings capability.
    """
    family = registry_id_for(model_id).partition("/")[0]
    text_image = _TEXT_IMAGE_EMBEDDINGS.get(family)

    return text_image


def text_image_embeddings_enabled(text_image: TextImageEmbeddings) -> bool:
    """Whether the server configuration registers a text-image model.

    Args:
        text_image: Entry returned by ``text_image_embeddings_for``.

    Returns:
        True when every flag legacy registers the model under is on.
    """
    enabled = all(getattr(configuration, flag) for flag in text_image.flags)

    return enabled


def require_feature_vector_output(output_type: str) -> None:
    """Reject logits for a model without a classification head, as legacy does.

    Args:
        output_type: Requested image-embedding representation.

    Raises:
        ModelInputError: If the representation is not a feature vector.
    """
    if output_type != FEATURE_VECTOR_OUTPUT_TYPE:
        raise ModelInputError(
            message=f"Pretrained embedding models return only "
            f"`{FEATURE_VECTOR_OUTPUT_TYPE}` embeddings, requested `{output_type}`. "
            f"Logits are available for ResNet, ConvNeXt, ViT and DINOv3 classifiers.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )


def ensure_mask_decode_arguments_valid(request: Any) -> None:
    """Reject a mask decode mode or tradeoff factor the legacy server refuses.

    Args:
        request: Inference request carrying the optional mask decode fields.

    Raises:
        LegacyHTTPError: If the mode is unknown, or the factor is outside
            [0, 1] while the mode is ``tradeoff``.
    """
    mode = getattr(request, "mask_decode_mode", None)
    if mode is None:
        return

    if mode not in _MASK_DECODE_MODES:
        raise LegacyHTTPError(400, INVALID_MASK_DECODE_ARGUMENT_MESSAGE)

    if mode != "tradeoff":
        return

    factor = getattr(request, "tradeoff_factor", None)
    if factor is not None and not 0.0 <= float(factor) <= 1.0:
        raise LegacyHTTPError(400, INVALID_MASK_DECODE_ARGUMENT_MESSAGE)


def _masks_resolution_factor(request: Any) -> float:
    mode = getattr(request, "mask_decode_mode", None)
    if mode is None:
        return 1.0

    if mode in _MASK_DECODE_MODE_TO_RESOLUTION_FACTOR:
        return _MASK_DECODE_MODE_TO_RESOLUTION_FACTOR[mode]

    factor = getattr(request, "tradeoff_factor", None)
    resolution_factor = 0.0 if factor is None else float(factor)

    return resolution_factor


def ensure_request_supported(model_id: str, request: Any, route: Route) -> None:
    ignored = {
        name: getattr(request, name, default)
        for name, default in _IGNORED_DETECTION_OPTIONS
        if getattr(request, name, default) not in (None, default)
    }
    if ignored:
        logger.debug("Ignoring request options %s for model '%s'", ignored, model_id)


def _numeric_confidence(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LegacyHTTPError(501, f"confidence={value!r} is not supported.")
    return float(value)


def roboflow_confidence(value: Any) -> Optional[Union[float, str]]:
    if isinstance(value, str) and value in ("best", "default"):
        return value
    return _numeric_confidence(value)


def build_task_params(task_type: str, action: str, request: Any, route: Route) -> dict:
    params: dict = {}
    confidence = roboflow_confidence(getattr(request, "confidence", None))
    # Single-label classifiers ignore confidence in the model; anomaly detection
    # models decide with it, and use the model-eval value when the caller sent none
    # (the request field defaults to 0.4).
    caller_sent_confidence = task_type != "classification" or (
        "confidence" in getattr(request, "model_fields_set", ())
    )
    if confidence is not None and caller_sent_confidence:
        params["confidence"] = confidence
    for field in _DISABLE_PREPROC_FIELDS:
        if getattr(request, field, False):
            params[field] = True
    if task_type == "classification":
        include_anomaly_map = getattr(request, "include_anomaly_map", None)
        if include_anomaly_map is not None:
            params["include_anomaly_map"] = bool(include_anomaly_map)
    if task_type in _CONFIDENCE_ONLY_TASK_TYPES:
        return params
    iou_threshold = getattr(request, "iou_threshold", None)
    if iou_threshold is not None:
        params["iou_threshold"] = float(iou_threshold)
    max_detections = getattr(request, "max_detections", None)
    if max_detections is not None:
        params["max_detections"] = int(max_detections)
    class_agnostic_nms = getattr(request, "class_agnostic_nms", None)
    if class_agnostic_nms is not None:
        params["class_agnostic_nms"] = bool(class_agnostic_nms)
    if task_type == "instance-segmentation" and getattr(
        request, "allow_reduced_mask_resolution", False
    ):
        params["masks_resolution_factor"] = _masks_resolution_factor(request)
    if task_type == "keypoint-detection":
        keypoint_confidence = getattr(request, "keypoint_confidence", None)
        if keypoint_confidence is not None:
            params["key_points_threshold"] = float(keypoint_confidence)
    return params


def repack_prediction(
    task_type: str,
    action: str,
    prediction: Any,
    dims: Tuple[int, int],
    route: Route,
    request: Any,
) -> BaseModel:
    class_names = route.class_names
    if task_type == "object-detection":
        return repack_object_detection_response(prediction, dims, class_names, request)
    if task_type == "oriented-object-detection":
        return repack_oriented_object_detection_response(
            prediction, dims, class_names, request
        )
    if task_type == "instance-segmentation":
        return repack_instance_segmentation_response(
            prediction, dims, class_names, request
        )
    if task_type == "keypoint-detection":
        return repack_keypoints_response(
            prediction, dims, class_names, route.key_points_classes, request
        )
    if task_type == "classification":
        return repack_classification_response(prediction, dims, class_names, request)
    if task_type == "multi-label-classification":
        return repack_multi_label_classification_response(
            prediction, dims, class_names, request
        )
    if task_type == "semantic-segmentation":
        return repack_semantic_segmentation_response(
            prediction, dims, class_names, request
        )
    raise LegacyHTTPError(501, f"No response translation for task type '{task_type}'.")


def repack_object_detection_response(
    prediction: Any,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
    request: Any,
) -> ObjectDetectionInferenceResponse:
    detections = unwrap_single_prediction(prediction)
    xyxy = np.asarray(detections.xyxy, dtype=float).reshape(-1, 4)
    confidences = np.asarray(detections.confidence, dtype=float).reshape(-1)
    class_ids = np.asarray(detections.class_id).reshape(-1)
    class_filter = getattr(request, "class_filter", None)

    predictions: List[ObjectDetectionPrediction] = []
    for (x1, y1, x2, y2), confidence, class_id in zip(xyxy, confidences, class_ids):
        class_id_int = int(class_id)
        class_name = _class_name(class_names, class_id_int)
        if class_filter and class_name not in class_filter:
            continue
        predictions.append(
            ObjectDetectionPrediction(
                x=(float(x1) + float(x2)) / 2.0,
                y=(float(y1) + float(y2)) / 2.0,
                width=float(x2) - float(x1),
                height=float(y2) - float(y1),
                confidence=float(confidence),
                **{"class": class_name},
                class_id=class_id_int,
            )
        )
    width, height = dims
    return ObjectDetectionInferenceResponse(
        predictions=predictions,
        image=InferenceResponseImage(width=width, height=height),
    )


def repack_oriented_object_detection_response(
    prediction: Any,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
    request: Any,
) -> OrientedObjectDetectionInferenceResponse:
    """Repack rotated boxes of one image into the legacy response.

    Args:
        prediction: Oriented detections of one image, bare or in a one-item list.
        dims: Width and height of the request image.
        class_names: Class names of the model, indexed by class id.
        request: Inference request; its ``class_filter`` limits the classes kept.

    Returns:
        Response with every box as ``[cx, cy, width, height, theta]`` in
        original-image pixels and clockwise radians.
    """
    detections = unwrap_single_prediction(prediction)
    class_filter = getattr(request, "class_filter", None)

    predictions: List[OrientedObjectDetectionPrediction] = []
    for obb, confidence, class_id, heading in zip(
        detections.obb.tolist(),
        detections.confidence.tolist(),
        detections.class_id.tolist(),
        detections.heading.tolist(),
    ):
        class_name = _class_name(class_names, class_id)
        if class_filter and class_name not in class_filter:
            continue
        predictions.append(
            OrientedObjectDetectionPrediction(
                obb=obb,
                confidence=confidence,
                **{"class": class_name},
                class_id=class_id,
                heading=heading,
                detection_id=str(uuid.uuid4()),
            )
        )
    width, height = dims
    response = OrientedObjectDetectionInferenceResponse(
        predictions=predictions,
        image=InferenceResponseImage(width=width, height=height),
        class_heading=detections.image_metadata["class_heading"],
    )

    return response


def repack_instance_segmentation_response(
    prediction: Any,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
    request: Any,
) -> InstanceSegmentationInferenceResponse:
    detections = unwrap_single_prediction(prediction)
    return_in_rle = getattr(request, "response_mask_format", "polygon") == "rle"
    mask = detections.mask
    if hasattr(mask, "to_coco_rle_masks"):
        if return_in_rle:
            polys_or_rles = mask.to_coco_rle_masks()
        else:
            polys_or_rles = _rle_masks_to_polygons(mask)
    else:
        masks = np.asarray(mask)
        if return_in_rle:
            polys_or_rles = [_dense_mask_to_coco_rle(m) for m in masks]
        else:
            polys_or_rles = masks2poly(masks)

    xyxy = np.asarray(detections.xyxy, dtype=float).reshape(-1, 4)
    confidences = np.asarray(detections.confidence, dtype=float).reshape(-1)
    class_ids = np.asarray(detections.class_id).reshape(-1)
    class_filter = getattr(request, "class_filter", None)

    predictions = []
    for (x1, y1, x2, y2), mask_as_poly_or_rle, confidence, class_id in zip(
        xyxy, polys_or_rles, confidences, class_ids
    ):
        class_id_int = int(class_id)
        class_name = _class_name(class_names, class_id_int)
        if class_filter and class_name not in class_filter:
            continue
        common = dict(
            x=(float(x1) + float(x2)) / 2.0,
            y=(float(y1) + float(y2)) / 2.0,
            width=float(x2) - float(x1),
            height=float(y2) - float(y1),
            confidence=float(confidence),
            class_id=class_id_int,
        )
        if return_in_rle:
            if isinstance(mask_as_poly_or_rle["counts"], bytes):
                mask_as_poly_or_rle["counts"] = mask_as_poly_or_rle["counts"].decode(
                    "ascii"
                )
            predictions.append(
                InstanceSegmentationRLEPrediction(
                    rle=mask_as_poly_or_rle, **{"class": class_name}, **common
                )
            )
        else:
            predictions.append(
                InstanceSegmentationPrediction(
                    points=[
                        {"x": x, "y": y}
                        for x, y in np.asarray(mask_as_poly_or_rle).tolist()
                    ],
                    **{"class": class_name},
                    **common,
                )
            )
    width, height = dims
    image = InferenceResponseImage(width=width, height=height)
    original_image = None
    mask_metadata = None
    mask_size = getattr(detections, "mask_size", None)
    native_grid = getattr(request, "allow_reduced_mask_resolution", False)
    if native_grid and mask_size is not None:
        mask_height, mask_width = int(mask_size[0]), int(mask_size[1])
        image = InferenceResponseImage(width=mask_width, height=mask_height)
        original_image = InferenceResponseImage(width=width, height=height)
        mask_metadata = MaskCoordinateMetadata(
            height=mask_height,
            width=mask_width,
            scale_x=width / mask_size[1],
            scale_y=height / mask_size[0],
        )

    if mask_metadata is None:
        return InstanceSegmentationInferenceResponse(
            predictions=predictions, image=image
        )

    return InstanceSegmentationInferenceResponse(
        predictions=predictions,
        image=image,
        original_image=original_image,
        mask_metadata=mask_metadata,
    )


def project_mask_grid_to_original(prediction: dict, *, rle_to_polygons: bool) -> dict:
    """Project a mask-grid instance segmentation response onto the input image.

    Args:
        prediction: Serialized response carrying ``mask_metadata`` and
            ``original_image``.
        rle_to_polygons: Replace each RLE mask with its largest-contour polygon.

    Returns:
        An independent copy with boxes and polygon points in input-image
        coordinates and ``image`` set to the input dimensions.
    """
    metadata = prediction["mask_metadata"]
    projected = copy.deepcopy(prediction)
    projected["image"] = projected.pop("original_image")
    projected.pop("mask_metadata")
    for detection in projected.get("predictions", []):
        for key in ("x", "width"):
            detection[key] *= metadata["scale_x"]
        for key in ("y", "height"):
            detection[key] *= metadata["scale_y"]
        if rle_to_polygons and "rle" in detection:
            polygon = _rle_to_polygon(detection.pop("rle"))
            detection["points"] = [{"x": float(x), "y": float(y)} for x, y in polygon]
        for point in detection.get("points", []):
            point["x"] *= metadata["scale_x"]
            point["y"] *= metadata["scale_y"]

    return projected


def _rle_to_polygon(rle: dict) -> np.ndarray:
    from pycocotools import mask as mask_utils

    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    decoded = np.ascontiguousarray(
        mask_utils.decode({"size": list(rle["size"]), "counts": counts})
    )
    if not np.any(decoded):
        return np.zeros((0, 2), dtype=np.float32)

    polygon = mask2poly(decoded)

    return polygon


def repack_keypoints_response(
    prediction: Any,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
    key_points_classes: Optional[List[List[str]]],
    request: Any,
) -> KeypointsDetectionInferenceResponse:
    keypoints_obj, detections = _split_keypoints_prediction(prediction)
    if key_points_classes is None:
        raise LegacyHTTPError(
            500, "Keypoint class names are not available from the inference backend."
        )
    xyxy = np.asarray(detections.xyxy, dtype=float).reshape(-1, 4)
    confidences = np.asarray(detections.confidence, dtype=float).reshape(-1)
    class_ids = np.asarray(detections.class_id).reshape(-1)
    keypoints_xy = np.asarray(keypoints_obj.xy, dtype=float).tolist()
    keypoints_class_id = np.asarray(keypoints_obj.class_id).reshape(-1).tolist()
    keypoints_confidence = np.asarray(keypoints_obj.confidence, dtype=float).tolist()
    class_filter = getattr(request, "class_filter", None)

    predictions: List[KeypointsPrediction] = []
    for (
        (x1, y1, x2, y2),
        confidence,
        class_id,
        instance_keypoints_xy,
        instance_keypoints_class_id,
        instance_keypoints_confidence,
    ) in zip(
        xyxy,
        confidences,
        class_ids,
        keypoints_xy,
        keypoints_class_id,
        keypoints_confidence,
    ):
        class_id_int = int(class_id)
        class_name = _class_name(class_names, class_id_int)
        if class_filter and class_name not in class_filter:
            continue
        predictions.append(
            KeypointsPrediction(
                x=(float(x1) + float(x2)) / 2.0,
                y=(float(y1) + float(y2)) / 2.0,
                width=float(x2) - float(x1),
                height=float(y2) - float(y1),
                confidence=float(confidence),
                **{"class": class_name},
                class_id=class_id_int,
                keypoints=_instance_keypoints_to_response(
                    instance_keypoints_xy=instance_keypoints_xy,
                    instance_keypoints_confidence=instance_keypoints_confidence,
                    instance_keypoints_class_id=int(instance_keypoints_class_id),
                    key_points_classes=key_points_classes,
                ),
            )
        )
    width, height = dims
    return KeypointsDetectionInferenceResponse(
        predictions=predictions,
        image=InferenceResponseImage(width=width, height=height),
    )


def _instance_keypoints_to_response(
    instance_keypoints_xy: List[List[float]],
    instance_keypoints_confidence: List[float],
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
        results.append(
            Keypoint(
                x=x,
                y=y,
                confidence=confidence,
                class_id=keypoint_class_id,
                **{"class": keypoint_class_name},
            )
        )
    return results


def repack_classification_response(
    prediction: Any,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
    request: Any,
) -> ClassificationInferenceResponse:
    predicted = unwrap_single_prediction(prediction)
    anomaly_metadata = _anomaly_metadata(predicted)
    if anomaly_metadata is not None:
        return _repack_anomaly_detection_response(
            predicted, anomaly_metadata, dims, class_names
        )
    confidences = _classification_confidence_vector(predicted.confidence, class_names)
    raw_confidence = getattr(request, "confidence", None)
    confidence_threshold = (
        raw_confidence
        if isinstance(raw_confidence, (int, float))
        and not isinstance(raw_confidence, bool)
        else 0.5
    )
    class_predictions = []
    for class_id, class_name in enumerate(class_names):
        class_score = float(confidences[class_id])
        if class_score < confidence_threshold:
            continue
        class_predictions.append(
            {
                "class_id": class_id,
                "class": class_name,
                "confidence": round(class_score, 4),
            }
        )
    class_predictions = sorted(
        class_predictions, key=lambda x: x["confidence"], reverse=True
    )
    width, height = dims
    return ClassificationInferenceResponse(
        image=InferenceResponseImage(width=width, height=height),
        predictions=class_predictions,
        top=class_predictions[0]["class"] if class_predictions else "",
        confidence=class_predictions[0]["confidence"] if class_predictions else 0.0,
    )


def _anomaly_metadata(predicted: Any) -> Optional[dict]:
    images_metadata = getattr(predicted, "images_metadata", None)
    if not images_metadata:
        return None

    metadata = images_metadata[0]
    if not isinstance(metadata, dict) or "anomaly_score" not in metadata:
        return None

    return metadata


def _encode_anomaly_map(anomaly_map: Any) -> Dict[str, Any]:
    values = np.ascontiguousarray(anomaly_map, dtype=np.dtype("<f4"))
    if values.ndim != 2:
        raise ValueError(
            f"Anomaly map must be a 2-D array, got an array of shape {values.shape}."
        )
    height, width = values.shape
    return {
        "shape": [int(height), int(width)],
        "dtype": "float32",
        "data": base64.b64encode(values.tobytes()).decode("ascii"),
    }


def _repack_anomaly_detection_response(
    predicted: Any,
    metadata: dict,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
) -> AnomalyDetectionResponse:
    confidences = _classification_confidence_vector(predicted.confidence, class_names)
    top_class_id = int(np.asarray(predicted.class_id).reshape(-1)[0])
    class_predictions = [
        {
            "class_id": class_id,
            "class": class_names[class_id],
            "confidence": round(confidences[class_id], 4),
        }
        for class_id in (top_class_id, 1 - top_class_id)
    ]
    anomaly_map = metadata.get("anomaly_map")
    width, height = dims

    return AnomalyDetectionResponse(
        image=InferenceResponseImage(width=width, height=height),
        predictions=class_predictions,
        top=class_predictions[0]["class"],
        confidence=class_predictions[0]["confidence"],
        anomaly_score=metadata["anomaly_score"],
        anomaly_threshold=metadata["anomaly_threshold"],
        anomaly_scale=metadata["anomaly_scale"],
        is_anomalous=metadata["is_anomalous"],
        anomaly_map=(
            _encode_anomaly_map(anomaly_map) if anomaly_map is not None else None
        ),
    )


def repack_multi_label_classification_response(
    prediction: Any,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
    request: Any,
) -> MultiLabelClassificationInferenceResponse:
    predicted = unwrap_single_prediction(prediction)
    confidences = _classification_confidence_vector(predicted.confidence, class_names)
    image_predictions = {
        class_names[class_id]: {"confidence": float(confidence), "class_id": class_id}
        for class_id, confidence in enumerate(confidences)
    }
    predicted_classes = [
        class_names[int(class_id)]
        for class_id in np.asarray(predicted.class_ids).reshape(-1).tolist()
    ]
    width, height = dims
    return MultiLabelClassificationInferenceResponse(
        predictions=image_predictions,
        predicted_classes=predicted_classes,
        image=InferenceResponseImage(width=width, height=height),
    )


def _classification_confidence_vector(
    confidence: Any, class_names: Optional[List[str]]
) -> List[float]:
    confidences = np.asarray(confidence, dtype=float).reshape(-1)
    if not class_names or len(confidences) != len(class_names):
        raise LegacyHTTPError(
            500,
            f"Classification model output contains {len(confidences)} confidence "
            f"score(s), but class names metadata expects "
            f"{len(class_names) if class_names else 0}.",
        )
    return confidences.tolist()


def repack_semantic_segmentation_response(
    prediction: Any,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
    request: Any,
) -> SemanticSegmentationInferenceResponse:
    segmentation = unwrap_single_prediction(prediction)
    segmentation_map = np.asarray(segmentation.segmentation_map).astype(np.uint8)
    confidence_map = (np.asarray(segmentation.confidence) * 255).astype(np.uint8)
    class_map = {str(i): name for i, name in enumerate(class_names or [])}
    width, height = dims
    response_image = InferenceResponseImage(width=width, height=height)
    response_predictions = SemanticSegmentationPrediction(
        segmentation_mask=_png_b64(segmentation_map),
        confidence_mask=_png_b64(confidence_map),
        class_map=class_map,
        present_class_ids=np.unique(segmentation_map).astype(int).tolist(),
    )
    return SemanticSegmentationInferenceResponse(
        predictions=response_predictions,
        image=response_image,
    )


def masks2poly(masks: np.ndarray) -> List[np.ndarray]:
    segments = []
    for mask in masks:
        binary_mask = _as_binary_uint8(mask)
        support = _support_bbox(binary_mask)
        if support is None:
            segments.append(np.zeros((0, 2), dtype=np.float32))
            continue
        x0, y0, x1, y1 = support
        segments.append(mask2poly(binary_mask[y0:y1, x0:x1], offset=(x0, y0)))
    return segments


def masks2multipoly(masks: np.ndarray) -> List[List[np.ndarray]]:
    segments = []
    for mask in masks:
        binary_mask = _as_binary_uint8(mask)
        support = _support_bbox(binary_mask)
        if support is None:
            segments.append([np.zeros((0, 2), dtype=np.float32)])
            continue
        x0, y0, x1, y1 = support
        segments.append(_mask2multipoly(binary_mask[y0:y1, x0:x1], offset=(x0, y0)))
    return segments


def mask2poly(mask: np.ndarray, offset: Tuple[int, int] = (0, 0)) -> np.ndarray:
    contours = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset
    )[0]
    if contours:
        contours = np.array(
            contours[np.array([len(x) for x in contours]).argmax()]
        ).reshape(-1, 2)
    else:
        contours = np.zeros((0, 2))
    return contours.astype("float32")


def _mask2multipoly(
    mask: np.ndarray, offset: Tuple[int, int] = (0, 0)
) -> List[np.ndarray]:
    contours = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset
    )[0]
    if contours:
        return [contour.reshape(-1, 2).astype("float32") for contour in contours]
    return [np.zeros((0, 2)).astype("float32")]


def _support_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    rows = mask.max(axis=1, initial=0) > 0
    if not rows.any():
        return None
    y0, y1 = int(rows.argmax()), len(rows) - int(rows[::-1].argmax())
    cols = mask[y0:y1].max(axis=0) > 0
    return int(cols.argmax()), y0, len(cols) - int(cols[::-1].argmax()), y1


def _as_binary_uint8(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == np.bool_:
        binary_mask = mask
        if not binary_mask.flags.c_contiguous:
            binary_mask = np.ascontiguousarray(binary_mask)
        return binary_mask.view(np.uint8)
    if mask.dtype == np.uint8:
        return mask if mask.flags.c_contiguous else np.ascontiguousarray(mask)
    binary_mask = mask > 0
    if not binary_mask.flags.c_contiguous:
        binary_mask = np.ascontiguousarray(binary_mask)
    return binary_mask.view(np.uint8)


def unwrap_single_prediction(prediction: Any) -> Any:
    if isinstance(prediction, list):
        if len(prediction) != 1:
            raise LegacyHTTPError(
                500,
                f"Expected a single prediction from the inference backend, "
                f"got {len(prediction)}.",
            )
        return prediction[0]
    return prediction


def _split_keypoints_prediction(prediction: Any) -> Tuple[Any, Any]:
    if isinstance(prediction, tuple) and len(prediction) == 2:
        keypoints, detections = prediction
        keypoints = unwrap_single_prediction(keypoints)
        detections = unwrap_single_prediction(detections)
        if keypoints is None or detections is None:
            raise LegacyHTTPError(
                500, "Keypoints prediction from the inference backend is incomplete."
            )
        return keypoints, detections
    raise LegacyHTTPError(
        500, "Unexpected keypoints prediction shape from the inference backend."
    )


def _class_name(class_names: Optional[List[str]], class_id: int) -> str:
    if class_names and 0 <= class_id < len(class_names):
        return class_names[class_id]
    return str(class_id)


def _dense_mask_to_coco_rle(mask: np.ndarray) -> dict:
    from pycocotools import mask as mask_utils

    return mask_utils.encode(np.asfortranarray(np.asarray(mask).astype(np.uint8)))


_RLE_ROI_DECODE_MIN_PIXELS_PER_CHAR = 64
_RLE_ROI_DECODE_MAX_WIDTH_SHARE = 0.5


def _rle_masks_to_polygons(masks: Any) -> List[np.ndarray]:
    height, width = getattr(masks, "mask_size", None) or masks.image_size
    segments = []
    for counts in masks.masks:
        rle = {"size": [height, width], "counts": counts}
        bbox = _rle_support_bbox(rle, int(height), int(width))
        runs = None if bbox is None else _coco_rle_runs(counts, height * width)
        if runs is None:
            segments.append(_rle_full_frame_polygon(rle))
            continue
        x, y, w, h = bbox
        if w == 0:
            segments.append(np.zeros((0, 2), dtype=np.float32))
            continue
        roi = _decode_coco_rle_roi(runs, height, x, y, w, h)
        segments.append(mask2poly(roi, offset=(x, y)))
    return segments


def _rle_support_bbox(
    rle: dict, height: int, width: int
) -> Optional[Tuple[int, int, int, int]]:
    from pycocotools import mask as mask_utils

    if height * width >= 2**32:
        return None
    if len(rle["counts"]) * _RLE_ROI_DECODE_MIN_PIXELS_PER_CHAR >= height * width:
        return None
    x, y, w, h = (int(v) for v in mask_utils.toBbox(rle))
    if x + w > width or y + h > height:
        return None
    if w > width * _RLE_ROI_DECODE_MAX_WIDTH_SHARE:
        return None
    return x, y, w, h


def _rle_full_frame_polygon(rle: dict) -> np.ndarray:
    from pycocotools import mask as mask_utils

    decoded = np.ascontiguousarray(mask_utils.decode(rle))
    if not np.any(decoded):
        return np.zeros((0, 2), dtype=np.float32)
    return mask2poly(decoded)


def _coco_rle_runs(counts: Union[str, bytes], total: int) -> Optional[np.ndarray]:
    if isinstance(counts, str):
        counts = counts.encode()
    chars = np.frombuffer(counts, dtype=np.uint8).astype(np.int64) - 48
    if not len(chars) or chars[-1] & 0x20:
        return None
    ends = np.flatnonzero((chars & 0x20) == 0)
    starts = np.concatenate(([0], ends[:-1] + 1))
    shifts = 5 * (np.arange(len(chars)) - np.repeat(starts, ends - starts + 1))
    runs = np.add.reduceat((chars & 0x1F) << shifts, starts)
    negative = (chars[ends] & 0x10) != 0
    runs[negative] -= np.int64(1) << (shifts[ends[negative]] + 5)
    # Runs after the third are stored as deltas from the run two positions back.
    runs[2::2] = np.cumsum(runs[2::2])
    runs[1::2] = np.cumsum(runs[1::2])
    if runs.sum() != total or np.any(runs < 0):
        return None
    return runs


def _decode_coco_rle_roi(
    runs: np.ndarray, height: int, x: int, y: int, w: int, h: int
) -> np.ndarray:
    run_ends = np.cumsum(runs)
    first, last = x * height, (x + w) * height
    lengths = np.clip(run_ends, first, last) - np.clip(run_ends - runs, first, last)
    del run_ends
    band = np.repeat((np.arange(len(runs)) & 1).astype(np.uint8), lengths)
    return np.ascontiguousarray(band.reshape(w, height)[:, y : y + h].T)


def _png_b64(image: np.ndarray) -> str:
    buffered = io.BytesIO()
    Image.fromarray(image).save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("ascii")


ACTION_CANDIDATES_BY_REQUEST_TYPE: Dict[str, Tuple[str, ...]] = {
    "SamEmbeddingRequest": ("embed",),
    "SamSegmentationRequest": ("segment",),
    "Sam2EmbeddingRequest": ("embed", "embed_images"),
    "Sam2SegmentationRequest": ("segment_with_visual_prompts", "segment"),
    "Sam3SegmentationRequest": ("segment_with_text_prompts",),
    "ClipImageEmbeddingRequest": ("embed_images",),
    "ClipTextEmbeddingRequest": ("embed_text",),
    "ClipCompareRequest": ("compare",),
    "PerceptionEncoderImageEmbeddingRequest": ("embed_images",),
    "PerceptionEncoderTextEmbeddingRequest": ("embed_text",),
    "PerceptionEncoderCompareRequest": ("compare",),
}

SYNTHESIZED_ACTIONS = frozenset({"compare"})

MOONDREAM_MODEL_CLASS = "MoonDream2HF"

_EMBEDDING_RESPONSE_CLASSES = {
    "ClipImageEmbeddingRequest": ClipEmbeddingResponse,
    "ClipTextEmbeddingRequest": ClipEmbeddingResponse,
    "ClipCompareRequest": ClipCompareResponse,
    "PerceptionEncoderImageEmbeddingRequest": PerceptionEncoderEmbeddingResponse,
    "PerceptionEncoderTextEmbeddingRequest": PerceptionEncoderEmbeddingResponse,
    "PerceptionEncoderCompareRequest": PerceptionEncoderCompareResponse,
}

_MAX_VALUE_BY_DTYPE = {np.dtype(np.uint8): 255, np.dtype(np.uint16): 65535}
_DEPTH_JPEG_QUALITY = 95
_METRIC_DEPTH_MODEL_CLASS_PREFIX = "YOLO26"


def is_moondream_backed(route: Route) -> bool:
    return route.model_class_name == MOONDREAM_MODEL_CLASS


def resolve_request_action(route: Route, request: Any) -> str:
    if is_moondream_backed(route) and "detect" in (route.actions or set()):
        return "detect"
    candidates = ACTION_CANDIDATES_BY_REQUEST_TYPE.get(type(request).__name__)
    if not candidates:
        return route.action
    if candidates[0] in SYNTHESIZED_ACTIONS:
        return candidates[0]
    actions = route.actions or set()
    for candidate in candidates:
        if candidate in actions:
            return candidate
    return route.action


FLORENCE2_MODEL_CLASS = "Florence2HF"
_VLM_CLASSES_REQUIRING_PROMPT = frozenset({FLORENCE2_MODEL_CLASS, "PaliGemmaHF"})
_VLM_CLASSES_KEEPING_SPECIAL_TOKENS = frozenset(
    {"PaliGemmaHF", "Qwen25VLHF", "Qwen3VLHF"}
)
_IGNORED_OCR_OPTIONS = (("language_codes", ["en"]), ("quantize", False))


def build_vlm_params(
    request: Any,
    *,
    model_class_name: Optional[str] = None,
    default_prompt: Optional[str] = None,
) -> dict:
    """Build the parameters of a prompt model call from a request.

    Args:
        request: Request entity; its prompt and generation options are read.
        model_class_name: Class name of the model, for per-family parameters.
        default_prompt: Prompt used when the request carries none; without it a
            request with no prompt gives ``None``, or a 400 for models that need
            one.

    Returns:
        Parameters of the model call.

    Raises:
        LegacyHTTPError: If the model needs a prompt and there is none.
    """
    prompt = getattr(request, "prompt", None) or default_prompt
    if prompt is None and model_class_name in _VLM_CLASSES_REQUIRING_PROMPT:
        raise LegacyHTTPError(400, f"{model_class_name} inference requires a prompt.")
    params: dict = {"prompt": prompt}
    if model_class_name == FLORENCE2_MODEL_CLASS:
        params["task"] = prompt.split(">")[0] + ">"
    max_new_tokens = getattr(request, "max_new_tokens", None)
    if max_new_tokens is not None:
        params["max_new_tokens"] = int(max_new_tokens)
    if getattr(request, "enable_thinking", False):
        params["enable_thinking"] = True
    if model_class_name in _VLM_CLASSES_KEEPING_SPECIAL_TOKENS:
        params["skip_special_tokens"] = False
    for field in _DISABLE_PREPROC_FIELDS:
        if getattr(request, field, False):
            params[field] = True
    return params


def ensure_ocr_request_supported(request: Any) -> None:
    ignored = {
        name: getattr(request, name, default)
        for name, default in _IGNORED_OCR_OPTIONS
        if getattr(request, name, default) != default
    }
    if ignored:
        logger.debug("Ignoring OCR request options %s", ignored)


def _owlv2_limit_params() -> dict:
    return {"iou_threshold": 0.3, "max_detections": configuration.MAX_DETECTIONS}


def build_open_vocabulary_params(request: Any) -> dict:
    classes = getattr(request, "text", None) or getattr(request, "classes", None)
    if not classes:
        raise LegacyHTTPError(
            501, "Open-vocabulary detection requires a list of classes."
        )
    params: dict = {"classes": [str(name) for name in classes]}
    confidence = _numeric_confidence(getattr(request, "confidence", None))
    if confidence is not None:
        params["confidence"] = confidence
    box_threshold = getattr(request, "box_threshold", None)
    if box_threshold is not None:
        params["box_confidence"] = float(box_threshold)
    text_threshold = getattr(request, "text_threshold", None)
    if text_threshold is not None:
        params["text_confidence"] = float(text_threshold)
    class_agnostic_nms = getattr(request, "class_agnostic_nms", None)
    if class_agnostic_nms is not None:
        params["class_agnostic_nms"] = bool(class_agnostic_nms)
    if isinstance(request, OwlV2TextInferenceRequest):
        params.update(_owlv2_limit_params())
    return params


def build_few_shot_params(request: Any, reference_images: List[bytes]) -> dict:
    reference_examples = [
        {
            "image": image,
            "boxes": [box.model_dump() for box in example.boxes],
        }
        for example, image in zip(request.training_data, reference_images)
    ]
    params: dict = {"reference_examples": reference_examples}
    confidence = _numeric_confidence(getattr(request, "confidence", None))
    if confidence is not None:
        params["confidence"] = confidence
    params.update(_owlv2_limit_params())
    return params


def few_shot_class_names(prediction: Any, request: Any) -> List[str]:
    detections = unwrap_single_prediction(prediction)
    class_names = (getattr(detections, "image_metadata", None) or {}).get("class_names")
    if class_names:
        return list(class_names)
    requested = sorted(
        {box.cls for example in request.training_data for box in example.boxes}
    )
    return requested


def requested_open_vocabulary_classes(request: Any) -> List[str]:
    classes = getattr(request, "text", None) or getattr(request, "classes", None) or []
    return [str(name) for name in classes]


def _embedding_response_class(request: Any):
    response_class = _EMBEDDING_RESPONSE_CLASSES.get(type(request).__name__)
    if response_class is None:
        raise LegacyHTTPError(
            501,
            f"Request type {type(request).__name__} is not supported for embedding "
            f"models.",
        )
    return response_class


def _embed_image_call(image: Any) -> dict:
    return {"action": "embed_images", "image": image, "params": {}}


def _embed_text_call(texts: List[str]) -> dict:
    return {"action": "embed_text", "image": None, "params": {"texts": list(texts)}}


def build_embedding_calls(
    action: str, request: Any
) -> Tuple[List[dict], Optional[List[str]]]:
    _embedding_response_class(request)
    max_batch_size = configuration.CLIP_MAX_BATCH_SIZE
    if action == "embed_images":
        if isinstance(request.image, list):
            if not request.image:
                raise LegacyHTTPError(400, "At least one image is required")
            if len(request.image) > max_batch_size:
                raise LegacyHTTPError(
                    400,
                    f"The maximum number of images that can be embedded at once is "
                    f"{max_batch_size}",
                )
            images = request.image
        else:
            images = [request.image]
        return [_embed_image_call(image) for image in images], None
    if action == "embed_text":
        texts = request.text if isinstance(request.text, list) else [request.text]
        if not texts:
            raise LegacyHTTPError(400, "At least one text is required")
        if (
            isinstance(request, PerceptionEncoderTextEmbeddingRequest)
            and len(texts) > max_batch_size
        ):
            raise LegacyHTTPError(
                400,
                f"The maximum number of texts that can be embedded at once is "
                f"{max_batch_size}",
            )
        return [_embed_text_call(texts)], None
    if action != "compare":
        raise LegacyHTTPError(501, f"Embedding action '{action}' is not supported.")
    if request.subject_type not in ("image", "text"):
        raise LegacyHTTPError(400, "subject_type must be either 'image' or 'text'")
    prompt = request.prompt
    prompt_keys = None
    if isinstance(prompt, dict) and not ("type" in prompt and "value" in prompt):
        prompt_keys = list(prompt.keys())
        prompt = [prompt[key] for key in prompt_keys]
    elif not isinstance(prompt, list):
        prompt = [prompt]
    if not prompt:
        raise LegacyHTTPError(400, "At least one prompt is required")
    if len(prompt) > max_batch_size:
        raise LegacyHTTPError(
            400,
            f"The maximum number of prompts that can be compared at once is "
            f"{max_batch_size}",
        )
    if request.subject_type == "image":
        calls = [_embed_image_call(request.subject)]
    else:
        calls = [_embed_text_call([request.subject])]
    if request.prompt_type == "image":
        calls.extend(_embed_image_call(image) for image in prompt)
    elif request.prompt_type == "text":
        calls.append(_embed_text_call(prompt))
    else:
        raise LegacyHTTPError(400, "prompt_type must be either 'image' or 'text'")
    return calls, prompt_keys


def repack_embedding_response(
    action: str,
    request: Any,
    results: List[Any],
    prompt_keys: Optional[List[str]] = None,
) -> BaseModel:
    response_class = _embedding_response_class(request)
    if action in ("embed_images", "embed_text"):
        return response_class(embeddings=_stack_embeddings(results).tolist())
    subject = _stack_embeddings(results[:1]).reshape(-1)
    prompts = _stack_embeddings(results[1:])
    similarities = [_cosine_similarity(subject, row) for row in prompts]
    if prompt_keys is not None:
        return response_class(similarity=dict(zip(prompt_keys, similarities)))
    return response_class(similarity=similarities)


def _stack_embeddings(results: List[Any]) -> np.ndarray:
    arrays = []
    for result in results:
        array = np.asarray(result, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        arrays.append(array)
    return np.concatenate(arrays, axis=0)


def _cosine_similarity(subject: np.ndarray, prompt: np.ndarray) -> float:
    denominator = float(np.linalg.norm(subject) * np.linalg.norm(prompt))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(subject, prompt) / denominator)


def build_image_embedding_params(request: Any) -> dict:
    """Model parameters of an image-embedding request.

    Args:
        request: Image-embedding request with its output type and
            preprocessing overrides.

    Returns:
        The output type and every preprocessing step the request disables.
    """
    params: dict = {"output_type": request.output_type}
    for field in _DISABLE_PREPROC_FIELDS:
        if getattr(request, field, False):
            params[field] = True

    return params


def pretrained_embedding_preprocessing(
    model_preprocessing: dict, *, overrides: dict
) -> dict:
    """Combine a pretrained or CLIP model's preprocessing with the request override.

    These models decode the image with or without EXIF auto-orientation, so
    that override changes their vectors; the classifier-only overrides do not
    apply to them.

    Args:
        model_preprocessing: The model's own fixed preprocessing configuration.
        overrides: Preprocessing steps the request disabled, as it stated them.

    Returns:
        The model preprocessing with the auto-orient override under
        ``overrides``.
    """
    preprocessing = {
        **model_preprocessing,
        "overrides": {
            "disable_preproc_auto_orient": overrides["disable_preproc_auto_orient"]
        },
    }

    return preprocessing


def make_embedding_info(model_id: str, info: dict, overrides: dict) -> EmbeddingInfo:
    """Identify the embedding space described by a model's embedding envelope.

    A classifier reports its ``image_pre_processing`` and ``network_input``
    configuration, which the request overrides change, so the overrides join
    its preprocessing. Pretrained embedding models and CLIP report their own
    fixed preprocessing, which only the auto-orient override joins.

    Args:
        model_id: Resolved model id that produced the vectors.
        info: Feature definition, dimension, normalization, the model's
            preprocessing configuration, backend and precision as reported by
            the model manager.
        overrides: Preprocessing steps the request disabled, as it stated them.

    Returns:
        The metadata with a space id hashed from the model id, feature
        definition, dimension, normalization and preprocessing.
    """
    model_preprocessing = info["preprocessing"]
    if all(key in model_preprocessing for key in _CLASSIFIER_PREPROCESSING_KEYS):
        preprocessing = {
            "image_pre_processing": model_preprocessing["image_pre_processing"],
            "network_input": model_preprocessing["network_input"],
            "overrides": overrides,
        }
    else:
        preprocessing = pretrained_embedding_preprocessing(
            model_preprocessing, overrides=overrides
        )

    identity = {
        "model_id": model_id,
        "feature_definition": info["feature_definition"],
        "dimension": info["dimension"],
        "normalization": info["normalization"],
        "preprocessing": preprocessing,
    }
    space_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    embedding_info = EmbeddingInfo(
        model_id=model_id,
        space_id=space_id,
        **{**info, "preprocessing": preprocessing},
    )

    return embedding_info


def repack_image_embeddings(
    results: List[Any], model_id: str, request: Any
) -> ImageEmbeddingResponse:
    """Build the image-embedding response from per-image model envelopes.

    Args:
        results: One embedding envelope per image, in input order.
        model_id: Resolved model id that produced the vectors.
        request: The image-embedding request answered.

    Returns:
        All vectors in input order with the metadata of their shared space.
    """
    embeddings = _stack_embeddings([result["embeddings"] for result in results])
    overrides = {
        field: getattr(request, field) for field in IMAGE_EMBEDDING_OVERRIDE_FIELDS
    }
    response = ImageEmbeddingResponse(
        embeddings=embeddings.tolist(),
        embedding_info=make_embedding_info(
            model_id, results[0]["embedding_info"], overrides
        ),
        inference_id=request.id,
    )

    return response


def repack_vlm_response(prediction: Any, dims: Tuple[int, int]) -> LMMInferenceResponse:
    response = unwrap_single_prediction(prediction)
    if not isinstance(response, (str, dict)):
        response = str(response)
    width, height = dims
    return LMMInferenceResponse(
        response=response,
        image=InferenceResponseImage(width=width, height=height),
    )


def repack_moondream_detection(
    prediction: Any, request: Any, dims: Tuple[int, int]
) -> ObjectDetectionInferenceResponse:
    detections = unwrap_single_prediction(prediction)
    xyxy = np.asarray(detections.xyxy, dtype=float).reshape(-1, 4)
    prompt = getattr(request, "prompt", None)
    predictions: List[ObjectDetectionPrediction] = []
    for x1, y1, x2, y2 in xyxy:
        predictions.append(
            ObjectDetectionPrediction(
                x=(float(x1) + float(x2)) / 2.0,
                y=(float(y1) + float(y2)) / 2.0,
                width=float(x2) - float(x1),
                height=float(y2) - float(y1),
                confidence=1.0,
                **{"class": prompt if prompt is not None else ""},
                class_id=0,
            )
        )
    width, height = dims
    return ObjectDetectionInferenceResponse(
        predictions=predictions,
        image=InferenceResponseImage(width=width, height=height),
    )


def is_metric_depth_model_class(model_class_name: Optional[str]) -> bool:
    return (model_class_name or "").startswith(_METRIC_DEPTH_MODEL_CLASS_PREFIX)


def repack_depth_estimation(prediction: Any, *, invert: bool = False) -> dict:
    depth_map = np.asarray(unwrap_single_prediction(prediction), dtype=np.float32)
    depth_min = float(depth_map.min())
    depth_max = float(depth_map.max())
    if depth_max == depth_min:
        raise LegacyHTTPError(500, "Depth map has no variation (min equals max)")
    if invert:
        normalized_depth = (depth_max - depth_map) / (depth_max - depth_min)
    else:
        normalized_depth = (depth_map - depth_min) / (depth_max - depth_min)
    colored_depth = cv2.applyColorMap(
        (normalized_depth * 255.0).astype(np.uint8), cv2.COLORMAP_VIRIDIS
    )
    success, buffer = cv2.imencode(
        ".jpg", colored_depth, [int(cv2.IMWRITE_JPEG_QUALITY), _DEPTH_JPEG_QUALITY]
    )
    if not success:
        raise LegacyHTTPError(500, "Could not encode depth map visualization as JPEG")
    return {
        "normalized_depth": normalized_depth,
        "image": {"base64_image": base64.b64encode(buffer.tobytes()).decode("ascii")},
    }


def _encode_normalized_depth_to_png(
    normalized_depth: np.ndarray, dtype: np.dtype
) -> str:
    depth = np.asarray(normalized_depth, dtype=np.float32)
    max_value = _MAX_VALUE_BY_DTYPE[np.dtype(dtype)]
    quantized = np.round(np.clip(depth, 0.0, 1.0) * max_value).astype(dtype)
    success, buffer = cv2.imencode(".png", quantized)
    if not success:
        raise LegacyHTTPError(500, "Could not encode normalized depth map as PNG")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def encode_normalized_depth_to_png16(normalized_depth: np.ndarray) -> str:
    return _encode_normalized_depth_to_png(normalized_depth, np.uint16)


def encode_normalized_depth_to_png8(normalized_depth: np.ndarray) -> str:
    return _encode_normalized_depth_to_png(normalized_depth, np.uint8)


def repack_structured_ocr_response(
    prediction: Any,
    dims: Tuple[int, int],
    class_names: Optional[List[str]],
    request: Any,
    generate_bounding_boxes: Optional[bool] = None,
    class_from_text: bool = False,
    constant_confidence: Optional[float] = None,
) -> OCRInferenceResponse:
    if not (isinstance(prediction, tuple) and len(prediction) == 2):
        raise LegacyHTTPError(
            500,
            "Unexpected structured OCR prediction shape from the inference backend.",
        )
    texts, detections = prediction
    text = unwrap_single_prediction(texts)
    width, height = dims
    response = OCRInferenceResponse(
        result=text if isinstance(text, str) else str(text),
        time=0.0,
    )
    if generate_bounding_boxes is None:
        generate_bounding_boxes = getattr(request, "generate_bounding_boxes", False)
    if generate_bounding_boxes:
        detections = unwrap_single_prediction(detections)
        boxes = repack_object_detection_response(detections, dims, class_names, request)
        if class_from_text:
            box_texts = [
                meta.get("text")
                for meta in (getattr(detections, "bboxes_metadata", None) or [])
            ]
            for box, box_text in zip(boxes.predictions, box_texts):
                if box_text is not None:
                    box.class_name = box_text
        if constant_confidence is not None:
            for box in boxes.predictions:
                box.confidence = constant_confidence
        response.predictions = boxes.predictions
        response.image = InferenceResponseImage(width=width, height=height)
    return response


def repack_text_ocr_response(
    prediction: Any, dims: Tuple[int, int]
) -> OCRInferenceResponse:
    text = unwrap_single_prediction(prediction)
    return OCRInferenceResponse(
        result=text if isinstance(text, str) else str(text),
        time=0.0,
    )


BINARY_FORMAT_UNSUPPORTED_MESSAGE = (
    "format='binary' is not supported on inference_server."
)
_SAM_LOW_RES_MASK_SIZE = 256


def build_interactive_segmentation_params(
    action: str,
    request: Any,
    api_key: Optional[str],
    *,
    model_id: Optional[str] = None,
) -> dict:
    if action in ("embed", "embed_images"):
        params: dict = {}
        image_id = getattr(request, "image_id", None)
        if image_id is None and isinstance(request, SamEmbeddingRequest):
            return params
        if image_id is None:
            image_id = uuid.uuid4().hex
        params["image_hashes"] = [namespace_client_hash_id(image_id, api_key)]
        if action == "embed_images":
            params["return_embeddings"] = False
        return params
    if action == "segment":
        if type(request).__name__ == "SamSegmentationRequest":
            return _build_sam_segment_params(request, api_key)
        return _build_sam2_segment_params(request, api_key, model_id)
    if action == "segment_with_visual_prompts":
        params = _build_visual_prompt_params(request, api_key, model_id)
        binary = getattr(request, "format", None) == "binary"
        params["mask_format"] = "dense" if binary else "rle"
        params["return_logits"] = True
        return params
    if action == "segment_with_text_prompts":
        return _build_text_prompt_params(request)
    raise LegacyHTTPError(
        501, f"SAM action '{action}' is not supported on inference_server."
    )


def _build_sam_segment_params(request: Any, api_key: Optional[str]) -> dict:
    image = getattr(request, "image", None)
    image_id = getattr(request, "image_id", None)
    embeddings = getattr(request, "embeddings", None)
    if not image and image_id is None and embeddings is None:
        raise LegacyHTTPError(
            400, "Must provide either image, cached image_id, or embeddings"
        )
    response_format = getattr(request, "format", None)
    if response_format not in ("json", "binary"):
        raise LegacyHTTPError(400, f"Invalid format {response_format}")

    params: dict = {"multi_mask_output": False}
    if embeddings is not None:
        params["embeddings"] = _build_sam_embeddings_input(request, api_key)
    mask_input = getattr(request, "mask_input", None)
    if getattr(request, "has_mask_input", False):
        params["enforce_mask_input"] = True
        if mask_input is not None:
            mask_input = _decode_sam_mask_input(
                mask_input, getattr(request, "mask_input_format", "json")
            )
            params["mask_input"] = [mask_input]
    elif mask_input is not None:
        params["mask_input"] = mask_input
    if not getattr(request, "use_mask_input_cache", True):
        params["use_mask_input_cache"] = False
    point_coords = getattr(request, "point_coords", None)
    if point_coords is not None:
        params["point_coordinates"] = [[list(point) for point in point_coords]]
    point_labels = getattr(request, "point_labels", None)
    if point_labels is not None:
        params["point_labels"] = [list(point_labels)]
    if image_id is not None and embeddings is None:
        params["image_hashes"] = [namespace_client_hash_id(image_id, api_key)]
    return params


def _build_sam_embeddings_input(request: Any, api_key: Optional[str]) -> dict:
    image = getattr(request, "image", None)
    image_id = getattr(request, "image_id", None)
    orig_im_size = getattr(request, "orig_im_size", None)
    if not image:
        if image_id is None:
            raise LegacyHTTPError(400, "image_id is required when image not provided")
        if orig_im_size is None:
            raise LegacyHTTPError(
                400,
                "orig_im_size is required when image not provided and embeddings "
                "are injected by client.",
            )
        if not (
            len(orig_im_size) == 2
            and all(isinstance(side, int) and side > 0 for side in orig_im_size)
        ):
            raise LegacyHTTPError(
                400, "orig_im_size must be two positive integers [height, width]"
            )

    embeddings = request.embeddings
    if getattr(request, "embeddings_format", "json") == "binary":
        embeddings = np.load(io.BytesIO(base64.b64decode(embeddings)))
        if not isinstance(embeddings, np.ndarray):
            raise LegacyHTTPError(400, "Binary embeddings must be a single .npy array")
    else:
        try:
            embeddings = np.asarray(embeddings, dtype=np.float32)
        except (ValueError, TypeError):
            raise LegacyHTTPError(400, "embeddings must be a rectangular numeric array")

    wire = {
        "embeddings": embeddings,
        "image_hash": (
            namespace_client_hash_id(image_id, api_key)
            if image_id is not None
            else None
        ),
        "image_size_hw": [orig_im_size[0], orig_im_size[1]] if not image else None,
    }
    return wire


def _decode_sam_mask_input(mask_input: Any, mask_input_format: Optional[str]) -> Any:
    if mask_input_format == "json":
        size = _SAM_LOW_RES_MASK_SIZE
        rasters = np.zeros((len(mask_input), size, size), dtype=np.uint8)
        for index, polygon in enumerate(mask_input):
            points = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(rasters[index], [points], 1)
        return rasters
    if mask_input_format == "binary":
        decoded = np.load(io.BytesIO(base64.b64decode(mask_input)))
        if not isinstance(decoded, np.ndarray):
            raise LegacyHTTPError(400, "Binary mask_input must be a single .npy array")
        return decoded
    return mask_input


def _build_sam2_segment_params(
    request: Any, api_key: Optional[str], model_id: Optional[str]
) -> dict:
    response_format = getattr(request, "format", None)
    if response_format not in ("json", "rle", "binary"):
        raise LegacyHTTPError(400, f"Invalid format {response_format}")
    params = _build_visual_prompt_params(request, api_key, model_id)
    if not any(key in params for key in ("point_coordinates", "point_labels", "boxes")):
        params["point_coordinates"] = [[[0, 0]]]
        params["point_labels"] = [[-1]]
    params["return_logits"] = True
    return params


def _logits_cache_disabled(model_id: Optional[str]) -> bool:
    if (model_id or "").startswith("sam3/"):
        return configuration.DISABLE_SAM3_LOGITS_CACHE
    return configuration.DISABLE_SAM2_LOGITS_CACHE


def _build_visual_prompt_params(
    request: Any, api_key: Optional[str], model_id: Optional[str]
) -> dict:
    prompts = getattr(request, "prompts", None)
    if prompts is not None:
        args = prompts.to_sam2_inputs()
    else:
        args = {"point_coords": None, "point_labels": None, "box": None}
    point_coords = args.get("point_coords")
    point_labels = args.get("point_labels")
    boxes = args.get("box")
    if point_coords or point_labels:
        point_coords, point_labels = _pad_points(point_coords, point_labels)
    params: dict = {
        "multi_mask_output": bool(getattr(request, "multimask_output", True)),
    }
    if point_coords:
        params["point_coordinates"] = [point_coords]
    if point_labels:
        params["point_labels"] = [point_labels]
    if boxes:
        params["boxes"] = [boxes]
    image_id = getattr(request, "image_id", None)
    if image_id is not None:
        params["image_hashes"] = [namespace_client_hash_id(image_id, api_key)]
    cache_enabled = not _logits_cache_disabled(model_id)
    if getattr(request, "load_logits_from_cache", False):
        params["load_from_mask_input_cache"] = cache_enabled
    if getattr(request, "save_logits_to_cache", False):
        params["save_to_mask_input_cache"] = cache_enabled
    return params


def _pad_points(
    point_coords: Optional[List[list]], point_labels: Optional[List[list]]
) -> Tuple[Optional[List[list]], Optional[List[list]]]:
    if not point_coords or not point_labels:
        return point_coords, point_labels
    max_len = max(len(coords) for coords in point_coords)
    padded_coords = [
        list(coords) + [[0, 0]] * (max_len - len(coords)) for coords in point_coords
    ]
    padded_labels = [
        list(labels) + [-1] * (max_len - len(labels)) for labels in point_labels
    ]
    return padded_coords, padded_labels


def _build_text_prompt_params(request: Any) -> dict:
    if getattr(request, "format", None) == "binary":
        raise LegacyHTTPError(501, BINARY_FORMAT_UNSUPPORTED_MESSAGE)
    prompts = getattr(request, "prompts", None)
    if not prompts:
        raise LegacyHTTPError(
            501, "SAM3 concept segmentation requires prompts on inference_server."
        )
    threshold = float(getattr(request, "output_prob_thresh", None) or 0.5)
    for prompt in prompts:
        prompt_threshold = getattr(prompt, "output_prob_thresh", None)
        if prompt_threshold is not None:
            threshold = min(threshold, float(prompt_threshold))
    return {
        "prompts": [prompt.model_dump() for prompt in prompts],
        "output_prob_thresh": threshold,
        "max_detections": configuration.SAM3_MAX_DETECTIONS,
        "mask_format": "rle",
    }


def repack_interactive_segmentation_response(
    action: str, prediction: Any, request: Any, api_key: Optional[str]
) -> Union[BaseModel, bytes]:
    if action in ("embed", "embed_images"):
        return _repack_sam_embeddings(action, prediction, request, api_key)
    binary = getattr(request, "format", None) == "binary"
    if action == "segment":
        if type(request).__name__ == "SamSegmentationRequest":
            if binary:
                return _repack_sam_binary_masks(prediction)
            return _repack_sam_segmentation(prediction)
        if binary:
            return _repack_sam2_binary_masks(prediction)
        return _repack_sam2_segmentation(prediction, request)
    if action == "segment_with_visual_prompts":
        if binary:
            return _repack_sam_binary_masks(prediction)
        return _repack_visual_segmentation(prediction, request)
    if action == "segment_with_text_prompts":
        return _repack_text_segmentation(prediction, request)
    raise LegacyHTTPError(
        501,
        f"No response translation for SAM action '{action}' on inference_server.",
    )


def _pack_sam_masks(masks: np.ndarray, low_res_masks: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, masks=masks, low_res_masks=low_res_masks)
    return buffer.getvalue()


def _repack_sam_binary_masks(prediction: Any) -> bytes:
    result = unwrap_single_prediction(prediction)
    packed = _pack_sam_masks(np.asarray(result.masks), np.asarray(result.logits))
    return packed


def _repack_sam2_binary_masks(prediction: Any) -> bytes:
    result = unwrap_single_prediction(prediction)
    masks, _ = _choose_most_confident_sam_masks(result.masks, result.scores)
    logits, _ = _choose_most_confident_sam_masks(result.logits, result.scores)
    packed = _pack_sam_masks(masks, logits)
    return packed


def _repack_sam_embeddings(
    action: str, prediction: Any, request: Any, api_key: Optional[str]
) -> BaseModel:
    embeddings_obj = unwrap_single_prediction(prediction)
    if type(request).__name__ == "SamEmbeddingRequest":
        embeddings = np.asarray(embeddings_obj.embeddings)
        if getattr(request, "format", "json") == "binary":
            buffer = io.BytesIO()
            np.save(buffer, embeddings)
            return SamEmbeddingResponse(embeddings=buffer.getvalue(), time=0.0)
        return SamEmbeddingResponse(embeddings=embeddings.tolist(), time=0.0)
    image_id = getattr(request, "image_id", None)
    if image_id is None:
        image_id = getattr(embeddings_obj, "image_hash", None)
        if image_id:
            image_id = strip_tenant_namespace(image_id, api_key)
    if action == "embed_images":
        return Sam3EmbeddingResponse(image_id=image_id, time=0.0)
    return Sam2EmbeddingResponse(image_id=image_id, time=0.0)


def _repack_sam_segmentation(prediction: Any) -> SamSegmentationResponse:
    result = unwrap_single_prediction(prediction)
    masks = np.asarray(result.masks)
    if masks.dtype != np.bool_:
        masks = masks > 0.0
    low_res_masks = np.asarray(result.logits) > 0.0
    return SamSegmentationResponse(
        masks=[polygon.tolist() for polygon in masks2poly(masks)],
        low_res_masks=[polygon.tolist() for polygon in masks2poly(low_res_masks)],
        time=0.0,
    )


def _repack_sam2_segmentation(
    prediction: Any, request: Any
) -> Sam2SegmentationResponse:
    result = unwrap_single_prediction(prediction)
    masks, scores = _choose_most_confident_sam_masks(result.masks, result.scores)
    masks = np.asarray(masks) >= 0.0
    predictions = _sam_masks_to_predictions(
        masks, scores, getattr(request, "format", "json"), Sam2SegmentationPrediction
    )
    return Sam2SegmentationResponse(predictions=predictions, time=0.0)


def _repack_visual_segmentation(
    prediction: Any, request: Any
) -> Sam2SegmentationResponse:
    result = unwrap_single_prediction(prediction)
    response_format = getattr(request, "format", "polygon")
    if isinstance(result, dict):
        raw_masks = result.get("masks") or []
        if (
            response_format == "rle"
            and isinstance(raw_masks, list)
            and all(
                isinstance(mask, dict) and "size" in mask and "counts" in mask
                for mask in raw_masks
            )
        ):
            scores = [float(score) for score in result.get("scores") or []]
            predictions = [
                Sam2SegmentationPrediction(
                    masks=_passthrough_rle(mask), confidence=float(score), format="rle"
                )
                for mask, score in zip(raw_masks, scores)
            ]
            return Sam2SegmentationResponse(predictions=predictions, time=0.0)
        masks = _decode_coco_rle_masks(raw_masks)
        scores = [float(score) for score in result.get("scores") or []]
    else:
        masks, scores = _choose_most_confident_sam_masks(result.masks, result.scores)
    predictions = _sam_masks_to_predictions(
        masks, scores, response_format, Sam2SegmentationPrediction
    )
    return Sam2SegmentationResponse(predictions=predictions, time=0.0)


def _repack_text_segmentation(
    prediction: Any, request: Any
) -> Sam3SegmentationResponse:
    prompt_outputs = prediction
    if isinstance(prompt_outputs, dict):
        prompt_outputs = [prompt_outputs]
    if not isinstance(prompt_outputs, list) or not all(
        isinstance(output, dict) for output in prompt_outputs
    ):
        raise LegacyHTTPError(
            500,
            "Unexpected SAM3 text-prompt prediction shape from the inference backend.",
        )
    prompts = list(getattr(request, "prompts", None) or [])
    response_format = getattr(request, "format", "polygon")
    nms_iou_threshold = getattr(request, "nms_iou_threshold", None)
    keep_rle = response_format == "rle" and not (
        nms_iou_threshold is not None and prompts
    )
    if nms_iou_threshold is not None and prompts:
        response = _repack_text_segmentation_with_rle_nms(
            prompt_outputs, prompts, request, response_format, nms_iou_threshold
        )
        if response is not None:
            return response
    decoded: List[Tuple[int, Any, List[float]]] = []
    for output in prompt_outputs:
        index = int(output.get("prompt_index", len(decoded)))
        raw_masks = output.get("masks")
        if raw_masks is None:
            raw_masks = []
        if isinstance(raw_masks, list) and raw_masks and isinstance(raw_masks[0], dict):
            masks = raw_masks if keep_rle else _decode_coco_rle_masks(raw_masks)
        else:
            masks = np.asarray(raw_masks)
        scores = [float(score) for score in output.get("scores", [])]
        decoded.append((index, masks, scores))

    if nms_iou_threshold is not None and prompts:
        return _repack_text_segmentation_with_nms(
            decoded, prompts, request, response_format, float(nms_iou_threshold)
        )

    prompt_results = []
    for index, masks, scores in decoded:
        prompt = prompts[index] if index < len(prompts) else None
        prompt_threshold = getattr(prompt, "output_prob_thresh", None)
        if prompt_threshold is not None:
            kept = [i for i, score in enumerate(scores) if score >= prompt_threshold]
            if keep_rle and isinstance(masks, list):
                masks = [masks[i] for i in kept]
            else:
                masks = masks[kept] if len(kept) else masks[:0]
            scores = [scores[i] for i in kept]
        if keep_rle and isinstance(masks, list):
            predictions = [
                Sam3SegmentationPrediction(
                    masks=_passthrough_rle(mask), confidence=float(score), format="rle"
                )
                for mask, score in zip(masks, scores)
            ]
        else:
            predictions = _sam_masks_to_predictions(
                masks, scores, response_format, Sam3SegmentationPrediction
            )
        prompt_results.append(
            Sam3PromptResult(
                prompt_index=index,
                echo=_sam3_prompt_echo(index, prompt),
                predictions=predictions,
            )
        )
    return Sam3SegmentationResponse(prompt_results=prompt_results, time=0.0)


def _passthrough_rle(mask_dict: dict) -> dict:
    counts = mask_dict["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return {"size": [int(v) for v in mask_dict["size"]], "counts": counts}


def _repack_text_segmentation_with_nms(
    decoded: List[Tuple[int, np.ndarray, List[float]]],
    prompts: List[Any],
    request: Any,
    response_format: Any,
    nms_iou_threshold: float,
) -> Sam3SegmentationResponse:
    default_threshold = float(getattr(request, "output_prob_thresh", None) or 0.5)
    collected: List[Tuple[int, np.ndarray, float]] = []
    for index, masks, scores in decoded:
        prompt = prompts[index] if index < len(prompts) else None
        prompt_threshold = getattr(prompt, "output_prob_thresh", None)
        if prompt_threshold is None:
            prompt_threshold = default_threshold
        if masks.ndim != 3 or 0 in masks.shape:
            continue
        for mask, score in zip(masks, scores):
            if score >= prompt_threshold:
                collected.append((index, mask, float(score)))
    collected = _apply_cross_prompt_nms(collected, nms_iou_threshold)
    regrouped: Dict[int, List[Tuple[np.ndarray, float]]] = {
        i: [] for i in range(len(prompts))
    }
    for index, mask, score in collected:
        regrouped[index].append((mask, score))
    prompt_results = []
    for index, prompt in enumerate(prompts):
        bucket = regrouped.get(index, [])
        if bucket:
            masks = np.stack([mask for mask, _ in bucket], axis=0)
            scores = [score for _, score in bucket]
        else:
            masks = np.zeros((0, 0, 0), dtype=np.uint8)
            scores = []
        prompt_results.append(
            Sam3PromptResult(
                prompt_index=index,
                echo=_sam3_prompt_echo(index, prompt),
                predictions=_sam_masks_to_predictions(
                    masks, scores, response_format, Sam3SegmentationPrediction
                ),
            )
        )
    return Sam3SegmentationResponse(prompt_results=prompt_results, time=0.0)


_SAM3_RLE_NMS_MIN_PIXELS_PER_CHAR = 64


def _repack_text_segmentation_with_rle_nms(
    prompt_outputs: List[dict],
    prompts: List[Any],
    request: Any,
    response_format: Any,
    nms_iou_threshold: Any,
) -> Optional[Sam3SegmentationResponse]:
    if (response_format or "polygon") not in ("polygon", "json", "rle"):
        return None
    parsed_outputs = []
    for output in prompt_outputs:
        raw_masks = output.get("masks")
        if raw_masks is None:
            raw_masks = []
        if not isinstance(raw_masks, list):
            return None
        parsed = [_canonical_coco_rle(mask) for mask in raw_masks]
        if any(mask is None for mask in parsed):
            return None
        parsed_outputs.append(parsed)
    sizes = {tuple(rle["size"]) for parsed in parsed_outputs for rle in parsed}
    if len(sizes) > 1:
        return None
    decoded = []
    for output, parsed in zip(prompt_outputs, parsed_outputs):
        index = int(output.get("prompt_index", len(decoded)))
        scores = [float(score) for score in output.get("scores", [])]
        decoded.append((index, parsed, scores))
    nms_iou_threshold = float(nms_iou_threshold)
    default_threshold = float(getattr(request, "output_prob_thresh", None) or 0.5)
    collected = []
    for index, parsed, scores in decoded:
        prompt = prompts[index] if index < len(prompts) else None
        prompt_threshold = getattr(prompt, "output_prob_thresh", None)
        if prompt_threshold is None:
            prompt_threshold = default_threshold
        for mask, score in zip(parsed, scores):
            if score >= prompt_threshold:
                collected.append((index, mask, float(score)))
    if collected:
        keep = _nms_greedy_pycocotools_rles(
            [rle for _, rle, _ in collected],
            np.array([score for _, _, score in collected]),
            nms_iou_threshold,
        )
        collected = [collected[i] for i in range(len(collected)) if keep[i]]
    regrouped: Dict[int, List[Tuple[dict, float]]] = {
        i: [] for i in range(len(prompts))
    }
    for index, mask, score in collected:
        regrouped[index].append((mask, score))
    prompt_results = []
    for index, prompt in enumerate(prompts):
        predictions = [
            _sam3_rle_prediction(rle, score, response_format)
            for rle, score in regrouped.get(index, [])
        ]
        prompt_results.append(
            Sam3PromptResult(
                prompt_index=index,
                echo=_sam3_prompt_echo(index, prompt),
                predictions=predictions,
            )
        )
    return Sam3SegmentationResponse(prompt_results=prompt_results, time=0.0)


def _canonical_coco_rle(mask: Any) -> Optional[dict]:
    from pycocotools import mask as mask_utils

    if not isinstance(mask, dict) or "size" not in mask or "counts" not in mask:
        return None
    size, counts = mask["size"], mask["counts"]
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        return None
    if not all(isinstance(v, (int, np.integer)) for v in size):
        return None
    height, width = int(size[0]), int(size[1])
    if height <= 0 or width <= 0 or height * width >= 2**32:
        return None
    if not isinstance(counts, (str, bytes)):
        return None
    if len(counts) * _SAM3_RLE_NMS_MIN_PIXELS_PER_CHAR >= height * width:
        return None
    try:
        if isinstance(counts, str):
            counts = counts.encode("utf-8")
        runs = _coco_rle_runs(counts, height * width)
        if runs is None or not np.all(runs[1:] > 0):
            return None
        canonical = mask_utils.frPyObjects(
            {"size": [height, width], "counts": runs.tolist()}, height, width
        )
    except Exception:
        return None
    if canonical["counts"] != counts:
        return None
    return {"size": [height, width], "counts": counts}


def _sam3_rle_prediction(
    rle: dict, score: float, response_format: Any
) -> Sam3SegmentationPrediction:
    if response_format == "rle":
        return Sam3SegmentationPrediction(
            masks=_passthrough_rle(rle), confidence=float(score), format="rle"
        )
    return Sam3SegmentationPrediction(
        masks=[polygon.tolist() for polygon in _rle_mask_to_multipoly(rle)],
        confidence=float(score),
        format="polygon",
    )


def _rle_mask_to_multipoly(rle: dict) -> List[np.ndarray]:
    from pycocotools import mask as mask_utils

    height, width = rle["size"]
    bbox = _rle_support_bbox(rle, height, width)
    if bbox is None:
        return masks2multipoly(mask_utils.decode(rle)[None])[0]
    x, y, w, h = bbox
    if w == 0:
        return [np.zeros((0, 2), dtype=np.float32)]
    runs = _coco_rle_runs(rle["counts"], height * width)
    roi = _decode_coco_rle_roi(runs, height, x, y, w, h)
    return _mask2multipoly(roi, offset=(x, y))


def _sam3_prompt_echo(index: int, prompt: Any) -> Sam3PromptEcho:
    has_visual = bool(getattr(prompt, "boxes", None))
    return Sam3PromptEcho(
        prompt_index=index,
        type="visual" if has_visual else "text",
        text=getattr(prompt, "text", None),
        num_boxes=len(getattr(prompt, "boxes", None) or []) if has_visual else 0,
    )


def _decode_coco_rle_masks(mask_dicts: List[dict]) -> np.ndarray:
    from pycocotools import mask as mask_utils

    decoded = []
    for mask_dict in mask_dicts:
        counts = mask_dict["counts"]
        if isinstance(counts, str):
            counts = counts.encode("utf-8")
        decoded.append(
            mask_utils.decode({"size": mask_dict["size"], "counts": counts}).astype(
                bool
            )
        )
    if not decoded:
        return np.zeros((0, 0, 0), dtype=bool)
    return np.stack(decoded)


def _nms_greedy_pycocotools_rles(
    rles: List[dict], confidences: np.ndarray, iou_threshold: float
) -> np.ndarray:
    from pycocotools import mask as mask_utils

    num_detections = len(rles)
    if num_detections == 0:
        return np.array([], dtype=bool)
    sort_index = np.argsort(confidences)[::-1]
    sorted_rles = [rles[i] for i in sort_index]
    ious = mask_utils.iou(sorted_rles, sorted_rles, [0] * num_detections)
    keep = np.ones(num_detections, dtype=bool)
    for i in range(num_detections):
        if keep[i]:
            condition = ious[i, :] > iou_threshold
            keep[i + 1 :] = np.where(condition[i + 1 :], False, keep[i + 1 :])
    return keep[np.argsort(sort_index)]


def _apply_cross_prompt_nms(
    collected: List[Tuple[int, np.ndarray, float]], iou_threshold: float
) -> List[Tuple[int, np.ndarray, float]]:
    from pycocotools import mask as mask_utils

    if not collected:
        return collected
    rles = [
        mask_utils.encode(np.asfortranarray((mask > 0).astype(np.uint8)))
        for _, mask, _ in collected
    ]
    confidences = np.array([score for _, _, score in collected])
    keep = _nms_greedy_pycocotools_rles(rles, confidences, iou_threshold)
    return [collected[i] for i in range(len(collected)) if keep[i]]


def _choose_most_confident_sam_masks(
    masks: Any, scores: Any
) -> Tuple[np.ndarray, List[float]]:
    masks = np.asarray(masks)
    scores = np.asarray(scores, dtype=float)
    if masks.ndim == 3:
        masks = masks[None]
        scores = scores.reshape(1, -1)
    selected_masks = []
    selected_scores = []
    for prompt_masks, prompt_scores in zip(masks, scores):
        best = int(np.argsort(prompt_scores)[-1])
        selected_masks.append(prompt_masks[best])
        selected_scores.append(float(prompt_scores[best]))
    return np.asarray(selected_masks), selected_scores


def _sam_masks_to_predictions(
    masks: np.ndarray, scores: List[float], response_format: Any, prediction_cls
) -> list:
    response_format = response_format or "polygon"
    if response_format in ("polygon", "json"):
        polygons = masks2multipoly((np.asarray(masks) > 0).astype(np.uint8))
        return [
            prediction_cls(
                masks=[polygon.tolist() for polygon in mask_polygons],
                confidence=float(score),
                format="polygon",
            )
            for mask_polygons, score in zip(polygons, scores)
        ]
    if response_format == "rle":
        predictions = []
        for mask, score in zip(np.asarray(masks), scores):
            rle = _dense_mask_to_coco_rle(mask > 0)
            rle["counts"] = rle["counts"].decode("utf-8")
            predictions.append(
                prediction_cls(masks=rle, confidence=float(score), format="rle")
            )
        return predictions
    raise LegacyHTTPError(
        501, f"format={response_format!r} is not supported on inference_server."
    )
