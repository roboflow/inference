"""Rescaling and encoding of predictions registered as annotations."""

import json
from typing import List, Tuple

import cv2
import numpy as np

from inference_server.active_learning.entities import (
    CLASSIFICATION_TASK,
    INSTANCE_SEGMENTATION_TASK,
    KEYPOINTS_DETECTION_TASK,
    OBJECT_DETECTION_TASK,
    Prediction,
    PredictionFileType,
    PredictionFormatNotSupported,
    PredictionType,
    SerialisedPrediction,
)


def adjust_prediction_to_client_scaling_factor(
    prediction: dict,
    prediction_type: PredictionType,
    *,
    scale_x: float,
    scale_y: float,
    final_size_wh: Tuple[int, int],
) -> dict:
    """Rescale a prediction to the size of the image that gets registered.

    The prediction is modified in place.

    Args:
        prediction: Prediction in the response format of the server.
        prediction_type: Task type of the model.
        scale_x: Ratio of the registered image width to the original.
        scale_y: Ratio of the registered image height to the original.
        final_size_wh: Width and height of the registered image; the
            ``image`` field is set to it.

    Returns:
        The same prediction object, rescaled when the factor differs from 1.
    """
    if abs(scale_x - 1.0) < 1e-5 and abs(scale_y - 1.0) < 1e-5:
        return prediction

    if "image" in prediction:
        prediction["image"] = {
            "width": final_size_wh[0],
            "height": final_size_wh[1],
        }
    if predictions_should_not_be_post_processed(
        prediction=prediction, prediction_type=prediction_type
    ):
        return prediction

    if prediction_type == INSTANCE_SEGMENTATION_TASK:
        _rescale_rle_masks(
            predictions=prediction["predictions"],
            final_size_wh=final_size_wh,
        )
        prediction["predictions"] = (
            adjust_prediction_with_bbox_and_points_to_client_scaling_factor(
                predictions=prediction["predictions"],
                scale_x=scale_x,
                scale_y=scale_y,
                points_key="points",
            )
        )
    if prediction_type == KEYPOINTS_DETECTION_TASK:
        prediction["predictions"] = (
            adjust_prediction_with_bbox_and_points_to_client_scaling_factor(
                predictions=prediction["predictions"],
                scale_x=scale_x,
                scale_y=scale_y,
                points_key="keypoints",
            )
        )
    if prediction_type == OBJECT_DETECTION_TASK:
        prediction["predictions"] = (
            adjust_object_detection_predictions_to_client_scaling_factor(
                predictions=prediction["predictions"],
                scale_x=scale_x,
                scale_y=scale_y,
            )
        )

    return prediction


def _rescale_rle_masks(
    predictions: List[dict],
    final_size_wh: Tuple[int, int],
) -> None:
    from pycocotools import mask as mask_utils

    for detection in predictions:
        rle = detection.get("rle")
        if rle is None:
            continue

        height, width = rle["size"]
        new_width, new_height = final_size_wh
        counts = rle["counts"]
        if isinstance(counts, str):
            counts = counts.encode("ascii")
        decoded = mask_utils.decode({"size": [height, width], "counts": counts})
        resized = cv2.resize(
            decoded, (new_width, new_height), interpolation=cv2.INTER_NEAREST
        )
        encoded = mask_utils.encode(np.asfortranarray(resized.astype(np.uint8)))
        detection["rle"] = {
            "size": [new_height, new_width],
            "counts": encoded["counts"].decode("ascii"),
        }


def predictions_should_not_be_post_processed(
    prediction: dict, prediction_type: PredictionType
) -> bool:
    """Tell whether a prediction carries no coordinates to rescale.

    Args:
        prediction: Prediction in the response format of the server.
        prediction_type: Task type of the model.

    Returns:
        True for classification, stub and empty predictions.
    """
    return (
        "is_stub" in prediction
        or "predictions" not in prediction
        or CLASSIFICATION_TASK in prediction_type
        or len(prediction["predictions"]) == 0
    )


def adjust_object_detection_predictions_to_client_scaling_factor(
    predictions: List[dict],
    scale_x: float,
    scale_y: float,
) -> List[dict]:
    """Rescale the boxes of detections in place.

    Args:
        predictions: Detections with ``x``, ``y``, ``width`` and ``height``.
        scale_x: Factor the horizontal coordinates are multiplied by.
        scale_y: Factor the vertical coordinates are multiplied by.

    Returns:
        The rescaled detections.
    """
    result = []
    for prediction in predictions:
        prediction = adjust_bbox_coordinates_to_client_scaling_factor(
            bbox=prediction,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        result.append(prediction)

    return result


def adjust_prediction_with_bbox_and_points_to_client_scaling_factor(
    predictions: List[dict],
    scale_x: float,
    scale_y: float,
    points_key: str,
) -> List[dict]:
    """Rescale the boxes and the points of detections in place.

    Args:
        predictions: Detections with a box and a list of points.
        scale_x: Factor the horizontal coordinates are multiplied by.
        scale_y: Factor the vertical coordinates are multiplied by.
        points_key: Key of the points list in each detection.

    Returns:
        The rescaled detections.
    """
    result = []
    for prediction in predictions:
        prediction = adjust_bbox_coordinates_to_client_scaling_factor(
            bbox=prediction,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        if points_key in prediction:
            prediction[points_key] = adjust_points_coordinates_to_client_scaling_factor(
                points=prediction[points_key],
                scale_x=scale_x,
                scale_y=scale_y,
            )
        result.append(prediction)

    return result


def adjust_bbox_coordinates_to_client_scaling_factor(
    bbox: dict,
    scale_x: float,
    scale_y: float,
) -> dict:
    """Rescale one box in place.

    Args:
        bbox: Mapping with ``x``, ``y``, ``width`` and ``height``.
        scale_x: Factor the horizontal coordinates are multiplied by.
        scale_y: Factor the vertical coordinates are multiplied by.

    Returns:
        The same mapping, rescaled.
    """
    bbox["x"] = bbox["x"] * scale_x
    bbox["y"] = bbox["y"] * scale_y
    bbox["width"] = bbox["width"] * scale_x
    bbox["height"] = bbox["height"] * scale_y

    return bbox


def adjust_points_coordinates_to_client_scaling_factor(
    points: List[dict],
    scale_x: float,
    scale_y: float,
) -> List[dict]:
    """Rescale points in place.

    Args:
        points: Mappings with ``x`` and ``y``.
        scale_x: Factor the horizontal coordinates are multiplied by.
        scale_y: Factor the vertical coordinates are multiplied by.

    Returns:
        The rescaled points.
    """
    result = []
    for point in points:
        point["x"] = point["x"] * scale_x
        point["y"] = point["y"] * scale_y
        result.append(point)

    return result


def prediction_has_supported_annotation_format(
    prediction: Prediction,
    prediction_type: PredictionType,
) -> bool:
    """Tell whether a prediction can be encoded as an annotation.

    Args:
        prediction: Prediction in the response format of the server.
        prediction_type: Task type of the model.

    Returns:
        False for a classification prediction without a ``top`` class, which is
        what a multi-label prediction looks like; True otherwise.
    """
    return CLASSIFICATION_TASK not in prediction_type or "top" in prediction


def encode_prediction(
    prediction: Prediction,
    prediction_type: PredictionType,
) -> Tuple[SerialisedPrediction, PredictionFileType]:
    """Encode a prediction as the annotation file the platform accepts.

    Args:
        prediction: Prediction in the response format of the server.
        prediction_type: Task type of the model.

    Returns:
        The annotation content and its file type, ``json`` or ``txt``.

    Raises:
        PredictionFormatNotSupported: If the prediction is a classification
            without a ``top`` class.
    """
    if CLASSIFICATION_TASK not in prediction_type:
        return json.dumps(prediction), "json"

    if "top" in prediction:
        return prediction["top"], "txt"

    raise PredictionFormatNotSupported(
        "Prediction type or prediction format not supported."
    )
