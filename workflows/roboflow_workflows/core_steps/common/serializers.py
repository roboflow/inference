import logging
from copy import copy
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np
import supervision as sv
from roboflow_workflows._compat_names import get_logger
from roboflow_workflows.core_steps.common.keypoints import real_keypoints_count
from roboflow_workflows.execution_engine.constants import (
    AREA_CONVERTED_KEY_IN_INFERENCE_RESPONSE,
    AREA_CONVERTED_KEY_IN_SV_DETECTIONS,
    AREA_KEY_IN_INFERENCE_RESPONSE,
    AREA_KEY_IN_SV_DETECTIONS,
    BOUNDING_RECT_ANGLE_KEY_IN_INFERENCE_RESPONSE,
    BOUNDING_RECT_ANGLE_KEY_IN_SV_DETECTIONS,
    BOUNDING_RECT_HEIGHT_KEY_IN_INFERENCE_RESPONSE,
    BOUNDING_RECT_HEIGHT_KEY_IN_SV_DETECTIONS,
    BOUNDING_RECT_RECT_KEY_IN_INFERENCE_RESPONSE,
    BOUNDING_RECT_RECT_KEY_IN_SV_DETECTIONS,
    BOUNDING_RECT_WIDTH_KEY_IN_INFERENCE_RESPONSE,
    BOUNDING_RECT_WIDTH_KEY_IN_SV_DETECTIONS,
    CLASS_ID_KEY,
    CLASS_NAME_KEY,
    CONFIDENCE_KEY,
    DETECTED_CODE_KEY,
    DETECTION_ID_KEY,
    HEIGHT_KEY,
    IMAGE_DIMENSIONS_KEY,
    KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS,
    KEYPOINTS_CLASS_NAME_KEY_IN_SV_DETECTIONS,
    KEYPOINTS_CONFIDENCE_KEY_IN_SV_DETECTIONS,
    KEYPOINTS_KEY_IN_INFERENCE_RESPONSE,
    KEYPOINTS_XY_KEY_IN_SV_DETECTIONS,
    NEAREST_TARGET_DISTANCE_KEY,
    PARENT_COORDINATES_KEY,
    PARENT_DIMENSIONS_KEY,
    PARENT_ID_KEY,
    PARENT_ORIGIN_KEY,
    PATH_DEVIATION_KEY_IN_INFERENCE_RESPONSE,
    PATH_DEVIATION_KEY_IN_SV_DETECTIONS,
    POLYGON_KEY,
    POLYGON_KEY_IN_INFERENCE_RESPONSE,
    POLYGON_KEY_IN_SV_DETECTIONS,
    RLE_MASK_KEY_IN_INFERENCE_RESPONSE,
    RLE_MASK_KEY_IN_SV_DETECTIONS,
    ROOT_PARENT_COORDINATES_KEY,
    ROOT_PARENT_DIMENSIONS_KEY,
    ROOT_PARENT_ID_KEY,
    ROOT_PARENT_ORIGIN_KEY,
    SMOOTHED_SPEED_KEY_IN_INFERENCE_RESPONSE,
    SMOOTHED_SPEED_KEY_IN_SV_DETECTIONS,
    SMOOTHED_VELOCITY_KEY_IN_INFERENCE_RESPONSE,
    SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS,
    SPEED_KEY_IN_INFERENCE_RESPONSE,
    SPEED_KEY_IN_SV_DETECTIONS,
    TIME_IN_ZONE_KEY_IN_INFERENCE_RESPONSE,
    TIME_IN_ZONE_KEY_IN_SV_DETECTIONS,
    TRACKER_ID_KEY,
    VELOCITY_KEY_IN_INFERENCE_RESPONSE,
    VELOCITY_KEY_IN_SV_DETECTIONS,
    WIDTH_KEY,
    X_KEY,
    Y_KEY,
)
from roboflow_workflows.execution_engine.entities.base import (
    ActionRecognitionPrediction,
    ActionRecognitionResult,
    ParentOrigin,
    VideoMetadata,
    WorkflowImageData,
)

logger = get_logger(__name__)

MIN_SECRET_LENGTH_TO_REVEAL_PREFIX = 8
MIN_POLYGON_POINT_COUNT = 3
SERIALISE_RLE_KEY = "serialise_rle"


def serialise_sv_detections(detections: sv.Detections) -> dict:
    if detections.metadata.get("native_obb") or "native_obb" in detections.data:
        from roboflow_workflows.core_steps.common.oriented import serialise_native_obb

        return serialise_native_obb(detections)
    serialized_detections = []
    image_dimensions = None
    for xyxy, mask, confidence, class_id, tracker_id, data in detections:
        detection_dict = {}
        image_dimensions = data.get(IMAGE_DIMENSIONS_KEY)
        if isinstance(xyxy, np.ndarray):
            xyxy = xyxy.astype(float).tolist()
        x1, y1, x2, y2 = xyxy
        detection_dict[WIDTH_KEY] = abs(x2 - x1)
        detection_dict[HEIGHT_KEY] = abs(y2 - y1)
        detection_dict[X_KEY] = x1 + detection_dict[WIDTH_KEY] / 2
        detection_dict[Y_KEY] = y1 + detection_dict[HEIGHT_KEY] / 2

        detection_dict[CONFIDENCE_KEY] = float(confidence)
        detection_dict[CLASS_ID_KEY] = int(class_id)
        if mask is not None:
            if (
                POLYGON_KEY_IN_SV_DETECTIONS in data
                and data[POLYGON_KEY_IN_SV_DETECTIONS] is not None
                and len(data[POLYGON_KEY_IN_SV_DETECTIONS]) > 2
            ):
                polygon = data[POLYGON_KEY_IN_SV_DETECTIONS]
            else:
                polygon = mask_to_polygon(mask=mask)
            if polygon is None:
                # ignoring the whole instance
                continue
            detection_dict[POLYGON_KEY] = []
            for x, y in polygon:
                detection_dict[POLYGON_KEY].append(
                    {
                        X_KEY: float(x),
                        Y_KEY: float(y),
                    }
                )
        if tracker_id is not None:
            detection_dict[TRACKER_ID_KEY] = int(tracker_id)
        detection_dict[CLASS_NAME_KEY] = str(data["class_name"])
        detection_dict[DETECTION_ID_KEY] = str(data[DETECTION_ID_KEY])
        if PATH_DEVIATION_KEY_IN_SV_DETECTIONS in data:
            detection_dict[PATH_DEVIATION_KEY_IN_INFERENCE_RESPONSE] = data[
                PATH_DEVIATION_KEY_IN_SV_DETECTIONS
            ]
        if TIME_IN_ZONE_KEY_IN_SV_DETECTIONS in data:
            detection_dict[TIME_IN_ZONE_KEY_IN_INFERENCE_RESPONSE] = data[
                TIME_IN_ZONE_KEY_IN_SV_DETECTIONS
            ]
        if POLYGON_KEY_IN_SV_DETECTIONS in data:
            detection_dict[POLYGON_KEY_IN_INFERENCE_RESPONSE] = (
                data[POLYGON_KEY_IN_SV_DETECTIONS]
                .astype(float)
                .round()
                .astype(int)
                .tolist()
            )
        if (
            BOUNDING_RECT_ANGLE_KEY_IN_SV_DETECTIONS in data
            and BOUNDING_RECT_RECT_KEY_IN_SV_DETECTIONS in data
            and BOUNDING_RECT_HEIGHT_KEY_IN_SV_DETECTIONS in data
            and BOUNDING_RECT_WIDTH_KEY_IN_SV_DETECTIONS in data
        ):
            detection_dict[BOUNDING_RECT_ANGLE_KEY_IN_INFERENCE_RESPONSE] = data[
                BOUNDING_RECT_ANGLE_KEY_IN_SV_DETECTIONS
            ]
            detection_dict[BOUNDING_RECT_RECT_KEY_IN_INFERENCE_RESPONSE] = data[
                BOUNDING_RECT_RECT_KEY_IN_SV_DETECTIONS
            ]
            detection_dict[BOUNDING_RECT_HEIGHT_KEY_IN_INFERENCE_RESPONSE] = data[
                BOUNDING_RECT_HEIGHT_KEY_IN_SV_DETECTIONS
            ]
            detection_dict[BOUNDING_RECT_WIDTH_KEY_IN_INFERENCE_RESPONSE] = data[
                BOUNDING_RECT_WIDTH_KEY_IN_SV_DETECTIONS
            ]

        if PARENT_ID_KEY in data:
            detection_dict[PARENT_ID_KEY] = str(data[PARENT_ID_KEY])

        # Add parent origin metadata if detection is based on a crop/slice
        if (
            PARENT_ID_KEY in data
            and ROOT_PARENT_ID_KEY in data
            and str(data[PARENT_ID_KEY]) != str(data[ROOT_PARENT_ID_KEY])
        ):
            _attach_parent_metadata_to_detection_dict(
                detection_dict=detection_dict,
                data=data,
                coordinates_key=PARENT_COORDINATES_KEY,
                dimensions_key=PARENT_DIMENSIONS_KEY,
                origin_key=PARENT_ORIGIN_KEY,
            )

            detection_dict[ROOT_PARENT_ID_KEY] = str(data[ROOT_PARENT_ID_KEY])

            _attach_parent_metadata_to_detection_dict(
                detection_dict=detection_dict,
                data=data,
                coordinates_key=ROOT_PARENT_COORDINATES_KEY,
                dimensions_key=ROOT_PARENT_DIMENSIONS_KEY,
                origin_key=ROOT_PARENT_ORIGIN_KEY,
            )

        if (
            KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS in data
            and KEYPOINTS_CLASS_NAME_KEY_IN_SV_DETECTIONS in data
            and KEYPOINTS_CONFIDENCE_KEY_IN_SV_DETECTIONS in data
            and KEYPOINTS_XY_KEY_IN_SV_DETECTIONS in data
        ):
            kp_class_id = data[KEYPOINTS_CLASS_ID_KEY_IN_SV_DETECTIONS]
            kp_class_name = data[KEYPOINTS_CLASS_NAME_KEY_IN_SV_DETECTIONS]
            kp_confidence = data[KEYPOINTS_CONFIDENCE_KEY_IN_SV_DETECTIONS]
            kp_xy = data[KEYPOINTS_XY_KEY_IN_SV_DETECTIONS]
            # Drop the trailing padding slots so we never emit fabricated
            # keypoints for detections that carry fewer than the batch maximum.
            kp_count = real_keypoints_count(kp_class_name, total=len(kp_xy))
            detection_dict[KEYPOINTS_KEY_IN_INFERENCE_RESPONSE] = []
            for (
                keypoint_class_id,
                keypoint_class_name,
                keypoint_confidence,
                (x, y),
            ) in zip(
                kp_class_id[:kp_count],
                kp_class_name[:kp_count],
                kp_confidence[:kp_count],
                kp_xy[:kp_count],
            ):
                detection_dict[KEYPOINTS_KEY_IN_INFERENCE_RESPONSE].append(
                    {
                        "class_id": int(keypoint_class_id),
                        "class": str(keypoint_class_name),
                        "confidence": float(keypoint_confidence),
                        "x": float(x),
                        "y": float(y),
                    }
                )
        if DETECTED_CODE_KEY in data:
            detection_dict[DETECTED_CODE_KEY] = data[DETECTED_CODE_KEY]
        if VELOCITY_KEY_IN_SV_DETECTIONS in data:
            detection_dict[VELOCITY_KEY_IN_INFERENCE_RESPONSE] = data[
                VELOCITY_KEY_IN_SV_DETECTIONS
            ].tolist()
        if SPEED_KEY_IN_SV_DETECTIONS in data:
            detection_dict[SPEED_KEY_IN_INFERENCE_RESPONSE] = data[
                SPEED_KEY_IN_SV_DETECTIONS
            ].astype(float)
        if SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS in data:
            detection_dict[SMOOTHED_VELOCITY_KEY_IN_INFERENCE_RESPONSE] = data[
                SMOOTHED_VELOCITY_KEY_IN_SV_DETECTIONS
            ].tolist()
        if SMOOTHED_SPEED_KEY_IN_SV_DETECTIONS in data:
            detection_dict[SMOOTHED_SPEED_KEY_IN_INFERENCE_RESPONSE] = data[
                SMOOTHED_SPEED_KEY_IN_SV_DETECTIONS
            ].astype(float)
        if AREA_KEY_IN_SV_DETECTIONS in data:
            detection_dict[AREA_KEY_IN_INFERENCE_RESPONSE] = float(
                data[AREA_KEY_IN_SV_DETECTIONS]
            )
        if AREA_CONVERTED_KEY_IN_SV_DETECTIONS in data:
            detection_dict[AREA_CONVERTED_KEY_IN_INFERENCE_RESPONSE] = float(
                data[AREA_CONVERTED_KEY_IN_SV_DETECTIONS]
            )
        if NEAREST_TARGET_DISTANCE_KEY in data:
            nearest_target_distance = data[NEAREST_TARGET_DISTANCE_KEY]
            detection_dict[NEAREST_TARGET_DISTANCE_KEY] = (
                float(nearest_target_distance)
                if nearest_target_distance is not None
                else None
            )
        serialized_detections.append(detection_dict)
    image_metadata = {
        "width": None,
        "height": None,
    }  # TODO: this breaks the contract of
    # standard inference, but to fix that problem, we would need sv.Detections to provide
    # detection-level metadata.
    if image_dimensions is None:
        # Zero-row detections carry image dimensions in ``metadata`` (not per-row
        # ``data``, which the loop above never iterates). Producers that return
        # empty detections with ``metadata={IMAGE_DIMENSIONS_KEY: [h, w]}`` get
        # the same ``image.width`` / ``image.height`` as the tensor-native path.
        image_dimensions = detections.metadata.get(IMAGE_DIMENSIONS_KEY)
    if image_dimensions is not None:
        image_metadata = {
            "width": int(image_dimensions[1]),
            "height": int(image_dimensions[0]),
        }
    return {"image": image_metadata, "predictions": serialized_detections}


def _attach_parent_metadata_to_detection_dict(
    detection_dict: dict,
    data: Dict[str, Union[np.ndarray, list]],
    coordinates_key: str,
    dimensions_key: str,
    origin_key: str,
) -> None:
    if coordinates_key in data and dimensions_key in data:
        parent_coords = data[coordinates_key]
        parent_dims = data[dimensions_key]
        if isinstance(parent_coords, np.ndarray):
            parent_coords = parent_coords.astype(float).round().astype(int).tolist()
        if isinstance(parent_dims, np.ndarray):
            parent_dims = parent_dims.astype(float).round().astype(int).tolist()
        detection_dict[origin_key] = ParentOrigin(
            offset_x=parent_coords[0],
            offset_y=parent_coords[1],
            width=parent_dims[1],
            height=parent_dims[0],
        ).model_dump()


def mask_to_polygon(mask: np.ndarray) -> Optional[np.ndarray]:
    # masks here should be predicted by instance segmentation
    # model and in theory can only present SINGLE!!! shape
    # our response schema for InstanceSegmentationPrediction
    # (see `inference.core.entities.responses.inference.InstanceSegmentationPrediction`)
    # FROM THE BEGINNING were allowing to serialise single polygon that belongs to mask,
    # no hierarchy respected and multiple polygons are not taken into account.
    #
    # When multiple contours are present (speckle noise, resize aliasing, holes), pick the
    # largest by area. Contour order from findContours is not stable across resolutions —
    # taking contours[0] caused Dataset Upload to persist tiny edge speckles while the
    # bounding box still reflected the real instance (masks cut away at image edges).
    contours = _find_mask_contours(mask=mask)
    if len(contours) == 0:
        # nothing found - instance should be rejected
        return None
    if len(contours) > 1:
        logger.warning(
            f"Detected instance segmentation that has {len(contours)} in the mask, which by convention "
            "should not happen. We are taking the largest polygon by area to avoid exceptions, but if you "
            "see this warning - it may indicate that some model producing instance segmentation result "
            "works under different assumptions that models historically added into inference and that "
            "should be a signal to figure out more generic representation for instance seg predictions."
        )
    contour = max(contours, key=cv2.contourArea)
    contour = np.squeeze(contour, axis=1)
    if contour.ndim == 1:
        # single-point contour squeezes to shape (2,)
        contour = np.expand_dims(contour, axis=0)
    contour_padding = max(MIN_POLYGON_POINT_COUNT - contour.shape[0], 0)
    if contour_padding > 0:
        padding = np.repeat(
            np.expand_dims(contour[-1], axis=0), repeats=contour_padding, axis=0
        )
        return np.append(contour, padding, axis=0)
    return contour


def _find_mask_contours(mask: np.ndarray) -> Sequence[np.ndarray]:
    if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.ndim != 2:
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) == 0:
        return ()
    y1, y2 = int(rows[0]), int(rows[-1]) + 1
    columns = np.flatnonzero(mask[y1:y2].any(axis=0))
    x1, x2 = int(columns[0]), int(columns[-1]) + 1
    contours, _ = cv2.findContours(
        mask[y1:y2, x1:x2].astype(np.uint8),
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
        offset=(x1, y1),
    )
    return contours


def serialise_image(image: WorkflowImageData) -> Dict[str, Any]:
    result = {
        "type": "base64",
        "value": image.base64_image,
        "video_metadata": image.video_metadata.dict() if image.video_metadata else None,
    }

    parent_metadata = image.parent_metadata
    root_metadata = image.workflow_root_ancestor_metadata

    # Add parent origin metadata if image is a crop/slice
    if parent_metadata.parent_id != root_metadata.parent_id:
        result[PARENT_ID_KEY] = parent_metadata.parent_id
        result[PARENT_ORIGIN_KEY] = ParentOrigin.from_origin_coordinates_system(
            parent_metadata.origin_coordinates
        ).model_dump()

        result[ROOT_PARENT_ID_KEY] = root_metadata.parent_id
        result[ROOT_PARENT_ORIGIN_KEY] = ParentOrigin.from_origin_coordinates_system(
            root_metadata.origin_coordinates
        ).model_dump()

    return result


def serialize_video_metadata_kind(video_metadata: VideoMetadata) -> dict:
    return video_metadata.dict()


def serialize_action_recognition_prediction_kind(
    value: List[ActionRecognitionPrediction],
) -> List[dict]:
    return [entry.model_dump(by_alias=True) for entry in value]


def serialize_action_recognition_result_kind(
    value: ActionRecognitionResult,
) -> dict:
    return value.model_dump(mode="json", by_alias=True)


def serialize_wildcard_kind(value: Any) -> Any:
    if isinstance(value, WorkflowImageData):
        value = serialise_image(image=value)
    elif isinstance(value, dict):
        value = serialize_dict(elements=value)
    elif isinstance(value, list):
        value = serialize_list(elements=value)
    elif isinstance(value, sv.Detections):
        if value.metadata.get(SERIALISE_RLE_KEY) is True and (
            value.mask is not None
            or value.data.get(RLE_MASK_KEY_IN_SV_DETECTIONS) is not None
        ):
            return serialise_rle_sv_detections(detections=value)
        value = serialise_sv_detections(detections=value)
    elif isinstance(value, ActionRecognitionPrediction):
        # Without this the model reaches clients by field name, so the
        # timeline arrives as "class_name" where the kind declares "class".
        value = serialize_action_recognition_prediction_kind(value=[value])[0]
    elif isinstance(value, ActionRecognitionResult):
        value = serialize_action_recognition_result_kind(value=value)
    elif isinstance(value, datetime):
        value = serialize_timestamp(timestamp=value)
    return value


def serialize_list(elements: List[Any]) -> List[Any]:
    result = []
    for element in elements:
        element = serialize_wildcard_kind(value=element)
        result.append(element)
    return result


def serialize_dict(elements: Dict[str, Any]) -> Dict[str, Any]:
    serialized_result = {}
    for key, value in elements.items():
        value = serialize_wildcard_kind(value=value)
        serialized_result[key] = value
    return serialized_result


def serialize_secret(secret: str) -> str:
    if len(secret) < MIN_SECRET_LENGTH_TO_REVEAL_PREFIX:
        return "*" * MIN_SECRET_LENGTH_TO_REVEAL_PREFIX
    prefix = secret[:2]
    infix = "*" * MIN_SECRET_LENGTH_TO_REVEAL_PREFIX
    suffix = secret[-2:]
    return f"{prefix}{infix}{suffix}"


def serialize_timestamp(timestamp: datetime) -> str:
    return timestamp.isoformat()


def serialise_sv_detections_for_transport(detections: sv.Detections) -> dict:
    """Serialise detections for the custom-Python-block remote executor.

    Semantic segmentation blocks emit ``sv.Detections`` with ``mask=None``, the
    class masks stored as COCO RLE in ``data["rle_mask"]`` and no
    ``image_dimensions``. The plain serialiser drops the RLE and emits
    ``image: {width: None, height: None}``, which makes
    ``sv.Detections.from_inference`` raise on the receiving side. Keep the RLE
    and fill the image size from it so the payload deserialises everywhere.
    """
    if detections.data.get(RLE_MASK_KEY_IN_SV_DETECTIONS) is not None:
        serialised = serialise_rle_sv_detections(detections=detections)
    else:
        serialised = serialise_sv_detections(detections=detections)
    image = serialised.get("image") or {}
    if image.get("width") is None or image.get("height") is None:
        for prediction in serialised.get("predictions", []):
            rle = prediction.get(RLE_MASK_KEY_IN_INFERENCE_RESPONSE)
            size = rle.get("size") if isinstance(rle, dict) else None
            if size is not None and len(size) == 2:
                serialised["image"] = {"width": int(size[1]), "height": int(size[0])}
                break
    return serialised


def serialise_rle_sv_detections(detections: sv.Detections) -> dict:
    if (
        detections.metadata.get(SERIALISE_RLE_KEY) is True
        and detections.mask is not None
    ):
        # Downstream steps can edit the dense mask after the tracker encoded it.
        from roboflow_workflows.core_steps.common.utils import dense_masks_to_coco_rle

        rle_masks = dense_masks_to_coco_rle(detections.mask)
    else:
        rle_masks = detections.data.get(RLE_MASK_KEY_IN_SV_DETECTIONS)
    if rle_masks is None:
        raise ValueError(
            "No RLE masks found in detections.data['rle_mask']. "
            "This serializer requires RLE masks to be present."
        )

    # The shared serializer converts dense masks to polygons and drops an
    # instance when no contour exists. RLE can represent an empty mask, and the
    # generated polygon would be removed below anyway, so bypass that conversion
    # with a shallow copy. Only the copy's `mask` attribute is changed.
    detections_without_dense_masks = copy(detections)
    detections_without_dense_masks.mask = None
    result = serialise_sv_detections(detections=detections_without_dense_masks)

    for idx, detection_dict in enumerate(result["predictions"]):
        detection_dict.pop(POLYGON_KEY, None)

        if idx < len(rle_masks):
            rle = rle_masks[idx]
            if isinstance(rle.get("counts"), bytes):
                rle = {"size": rle["size"], "counts": rle["counts"].decode("utf-8")}
            detection_dict[RLE_MASK_KEY_IN_INFERENCE_RESPONSE] = rle

    return result
