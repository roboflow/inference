import base64
from typing import Any, Union

import cv2
import numpy as np
from roboflow_workflows.core_steps.common.query_language.entities.enums import (
    ImageProperty,
)
from roboflow_workflows.core_steps.common.query_language.errors import (
    InvalidInputTypeError,
    OperationError,
)
from roboflow_workflows.core_steps.common.query_language.operations.utils import (
    safe_stringify,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData


def _extract_size(image: WorkflowImageData) -> int:
    height, width = image.get_height_and_width()

    return height * width


def _extract_height(image: WorkflowImageData) -> int:
    height, _ = image.get_height_and_width()

    return height


def _extract_width(image: WorkflowImageData) -> int:
    _, width = image.get_height_and_width()

    return width


def _extract_aspect_ratio(image: WorkflowImageData) -> Union[int, float]:
    height, width = image.get_height_and_width()
    if height == 0:
        return 0

    return width / height


PROPERTY_EXTRACTORS = {
    ImageProperty.SIZE: _extract_size,
    ImageProperty.HEIGHT: _extract_height,
    ImageProperty.WIDTH: _extract_width,
    ImageProperty.ASPECT_RATIO: _extract_aspect_ratio,
}


def extract_image_property(
    value: Any, property_name: ImageProperty, execution_context: str, **kwargs
) -> bool:
    if not isinstance(value, WorkflowImageData):
        value_as_str = safe_stringify(value=value)
        raise InvalidInputTypeError(
            public_message=f"Executing extract_detections_property(...) in context {execution_context}, "
            f"expected WorkflowImageData object as value, got {value_as_str} of type {type(value)}",
            context=f"step_execution | roboflow_query_language_evaluation | {execution_context}",
        )
    try:
        return PROPERTY_EXTRACTORS[property_name](value)
    except Exception as e:
        raise OperationError(
            public_message=f"While Using operation extract_detections_property(...) in context {execution_context} "
            f"encountered error: {e}",
            context=f"step_execution | roboflow_query_language_evaluation | {execution_context}",
            inner_error=e,
        )


def encode_image_to_jpeg(
    value: Any, compression_level: int, execution_context: str, **kwargs
) -> bytes:
    if not isinstance(value, WorkflowImageData):
        value_as_str = safe_stringify(value=value)
        raise InvalidInputTypeError(
            public_message=f"Executing encode_image_to_jpeg(...) in context {execution_context}, "
            f"expected WorkflowImageData object as value, got {value_as_str} of type {type(value)}",
            context=f"step_execution | roboflow_query_language_evaluation | {execution_context}",
        )
    try:
        workflow_image: WorkflowImageData = value
        return _image_to_jpeg_bytes(
            image=workflow_image.numpy_image, compression_level=compression_level
        )
    except Exception as e:
        raise OperationError(
            public_message=f"While Using operation encode_image_to_jpeg(...) in context {execution_context} "
            f"encountered error: {e}",
            context=f"step_execution | roboflow_query_language_evaluation | {execution_context}",
            inner_error=e,
        )


def encode_image_to_base64(value: Any, execution_context: str, **kwargs) -> str:
    if not isinstance(value, WorkflowImageData):
        value_as_str = safe_stringify(value=value)
        raise InvalidInputTypeError(
            public_message=f"Executing encode_image_to_base64(...) in context {execution_context}, "
            f"expected WorkflowImageData object as value, got {value_as_str} of type {type(value)}",
            context=f"step_execution | roboflow_query_language_evaluation | {execution_context}",
        )
    try:
        workflow_image: WorkflowImageData = value
        return workflow_image.base64_image
    except Exception as e:
        raise OperationError(
            public_message=f"While Using operation encode_image_to_base64(...) in context {execution_context} "
            f"encountered error: {e}",
            context=f"step_execution | roboflow_query_language_evaluation | {execution_context}",
            inner_error=e,
        )


def _image_to_jpeg_bytes(image: np.ndarray, compression_level: int) -> bytes:
    encoding_param = [int(cv2.IMWRITE_JPEG_QUALITY), compression_level]
    success, img_encoded = cv2.imencode(".jpg", image, encoding_param)
    if not success:
        raise ValueError(f"Could not encode image into JPEG")
    return np.array(img_encoded).tobytes()
