from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
from dataclasses_json import DataClassJsonMixin
from PIL import Image

from inference_sdk.config import (  # noqa: F401
    ALL_ROBOFLOW_API_URLS,
    WORKFLOW_RUN_RETRIES_ENABLED,
    WORKFLOWS_PROFILING_DIRECTORY,
    outbound_service_secret,
    usage_source_tags,
)
from inference_sdk.http.errors import (
    InvalidParameterError,
    ModelTaskTypeNotSupportedError,
)
from inference_sdk.http.utils.iterables import remove_empty_values

ImagesReference = Union[np.ndarray, Image.Image, str]
VideoReference = str
Confidence = Union[float, Literal["best", "default"]]

DEFAULT_IMAGE_EXTENSIONS = ["jpg", "jpeg", "JPG", "JPEG", "png", "PNG"]

TaskType = str
CLASSIFICATION_TASK = "classification"
OBJECT_DETECTION_TASK = "object-detection"
ORIENTED_OBJECT_DETECTION_TASK = "oriented-object-detection"
INSTANCE_SEGMENTATION_TASK = "instance-segmentation"
KEYPOINTS_DETECTION_TASK = "keypoint-detection"
ACTION_RECOGNITION_TASK = "action-recognition"
DEFAULT_MAX_INPUT_SIZE = 1024


class ResizeScale(float):
    """Keep the numeric loader contract and carry the geometry of this image.

    The rounded output size and nominal ratio cannot identify the source size.
    RequestData keeps the scale with its image, outside the HTTP payload.
    Arithmetic and float(scale) return plain floats without the geometry.
    """

    original_size: Tuple[int, int]
    axis_scales: Tuple[float, float]

    def __new__(
        cls,
        ratio: float,
        original_size: Tuple[int, int],
        axis_scales: Tuple[float, float],
    ) -> "ResizeScale":
        scale = super().__new__(cls, ratio)
        scale.original_size = original_size
        scale.axis_scales = axis_scales
        return scale

    def __reduce__(
        self,
    ) -> Tuple[type, Tuple[float, Tuple[int, int], Tuple[float, float]]]:
        return type(self), (float(self), self.original_size, self.axis_scales)


@dataclass(frozen=True)
class ServerInfo(DataClassJsonMixin):
    """Dataclass for Information about the inference server.

    Attributes:
        name: The name of the inference server.
        version: The version of the inference server.
        uuid: The unique identifier of the inference server instance.
    """

    name: str
    version: str
    uuid: str


@dataclass(frozen=True)
class ModelDescription(DataClassJsonMixin):
    """Dataclass for model description.

    Attributes:
        model_id: The unique identifier of the model.
        task_type: The type of task the model is designed for.
        batch_size: The batch size for the model.
        input_height: The height of the input image.
        input_width: The width of the input image.
    """

    model_id: str
    task_type: TaskType
    batch_size: Optional[Union[int, str]] = None
    input_height: Optional[int] = None
    input_width: Optional[int] = None


@dataclass(frozen=True)
class RegisteredModels(DataClassJsonMixin):
    """Dataclass for registered models.

    Attributes:
        models: A list of model descriptions.
    """

    models: List[ModelDescription]


class HTTPClientMode(str, Enum):
    """Enum for the HTTP client mode.

    Attributes:
        V0: The version 0 of the HTTP client.
        V1: The version 1 of the HTTP client.
    """

    V0 = "v0"
    V1 = "v1"


class ApiKeyTransport(str, Enum):
    """Enum for the channel used to send the Roboflow API key to the server.

    Attributes:
        LEGACY: Today's behaviour byte-for-byte - the key travels as the
            `api_key` query parameter (API v0) or JSON-body field (API v1).
            Works against every server version.
        BOTH: Legacy channels untouched, plus an `Authorization: Bearer
            <api_key>` header on top. Safe against every server version -
            older servers ignore the header, newer servers read the header
            first (it carries the same key as the legacy channels).
        HEADER: The key travels ONLY in the `Authorization: Bearer <api_key>`
            header - no key in URLs or request bodies. Requires an inference
            server with header-based auth support; against an older server
            requests are keyless.
    """

    LEGACY = "legacy"
    BOTH = "both"
    HEADER = "header"


class VisualisationResponseFormat(str, Enum):
    """Enum for the visualisation response format.

    Attributes:
        BASE64: The base64 format.
        NUMPY: The numpy format.
        PILLOW: The pillow format.
    """

    BASE64 = "base64"
    NUMPY = "numpy"
    PILLOW = "pillow"


@dataclass(frozen=True)
class InferenceConfiguration:
    """Dataclass for inference configuration.

    Attributes:
        confidence_threshold: The confidence threshold for the inference.
        keypoint_confidence_threshold: The keypoint confidence threshold for the inference.
        format: The format for the inference.
        mask_decode_mode: The mask decode mode for the inference.
        tradeoff_factor: The tradeoff factor for the inference.
        allow_reduced_mask_resolution: Return boxes, polygon points and RLE masks
            on the selected mask grid with inference_models. Defaults to False.
            Legacy backend behavior is unchanged.
        max_candidates: The maximum number of candidates for the inference.
        max_detections: The maximum number of detections for the inference.
        iou_threshold: The intersection over union threshold for the inference.
        stroke_width: The stroke width for the inference.
    """

    confidence_threshold: Optional[Confidence] = None
    keypoint_confidence_threshold: Optional[float] = None
    format: Optional[str] = None
    mask_decode_mode: Optional[str] = None
    tradeoff_factor: Optional[float] = None
    max_candidates: Optional[int] = None
    max_detections: Optional[int] = None
    iou_threshold: Optional[float] = None
    stroke_width: Optional[int] = None
    count_inference: Optional[bool] = None
    service_secret: Optional[str] = None
    disable_preproc_auto_orientation: Optional[bool] = None
    disable_preproc_contrast: Optional[bool] = None
    disable_preproc_grayscale: Optional[bool] = None
    disable_preproc_static_crop: Optional[bool] = None
    class_agnostic_nms: Optional[bool] = None
    class_filter: Optional[List[str]] = None
    fix_batch_size: Optional[bool] = None
    include_anomaly_map: Optional[bool] = None
    visualize_predictions: bool = False
    visualize_labels: Optional[bool] = None
    output_visualisation_format: VisualisationResponseFormat = (
        VisualisationResponseFormat.BASE64
    )
    image_extensions_for_directory_scan: Optional[List[str]] = field(
        default_factory=lambda: DEFAULT_IMAGE_EXTENSIONS,
    )
    client_downsizing_disabled: bool = True
    default_max_input_size: int = DEFAULT_MAX_INPUT_SIZE
    disable_active_learning: bool = False
    active_learning_target_dataset: Optional[str] = None
    max_concurrent_requests: int = 1
    max_batch_size: int = 1
    source: Optional[str] = None
    source_info: Optional[str] = None
    profiling_directory: str = WORKFLOWS_PROFILING_DIRECTORY
    workflow_run_retries_enabled: bool = WORKFLOW_RUN_RETRIES_ENABLED
    response_mask_format: Optional[Literal["polygon", "rle"]] = None
    # None means "not chosen by the user" - the client resolves it to LEGACY
    # and emits a one-time recommendation to move to the header transport.
    # Pass "legacy" explicitly to keep the old behaviour silently.
    api_key_transport: Optional[Union[str, ApiKeyTransport]] = None

    allow_reduced_mask_resolution: bool = False

    def __post_init__(self) -> None:
        # Normalise the transport to the enum so the client can rely on
        # identity checks. NOTE: this field configures the credential CHANNEL
        # only - it is deliberately absent from every to_*_parameters()
        # allowlist below, so it can never leak onto the wire.
        if self.api_key_transport is None:
            return
        try:
            object.__setattr__(
                self, "api_key_transport", ApiKeyTransport(self.api_key_transport)
            )
        except ValueError:
            raise InvalidParameterError(
                f"Invalid api_key_transport: {self.api_key_transport}. Expected "
                f"one of: {[transport.value for transport in ApiKeyTransport]}."
            )

    @classmethod
    def init_default(cls) -> "InferenceConfiguration":
        return cls()

    def to_api_call_parameters(
        self, client_mode: HTTPClientMode, task_type: TaskType
    ) -> Dict[str, Any]:
        """Convert the current configuration to API call parameters.

        Args:
            client_mode: The HTTP client mode.
            task_type: The type of task the model is designed for.

        Returns:
            Dict[str, Any]: The API call parameters.
        """
        if client_mode is HTTPClientMode.V0:
            return self.to_legacy_call_parameters()
        if task_type in {OBJECT_DETECTION_TASK, ORIENTED_OBJECT_DETECTION_TASK}:
            return self.to_object_detection_parameters()
        if task_type == INSTANCE_SEGMENTATION_TASK:
            return self.to_instance_segmentation_parameters()
        if task_type == CLASSIFICATION_TASK:
            return self.to_classification_parameters()
        if task_type == KEYPOINTS_DETECTION_TASK:
            return self.to_keypoints_detection_parameters()
        raise ModelTaskTypeNotSupportedError(
            f"Model task {task_type} is not supported by API v1 client."
        )

    def to_source_parameters(self, *, include_origin: bool = False) -> Dict[str, str]:
        """Resolve usage attribution for an outgoing request.

        The request's context overrides block defaults, matching the collector's
        in-process attribution. Outside that context, explicit SDK configuration
        is preserved.

        Args:
            include_origin (bool): Include query-only provenance so the legacy
                route distinguishes inherited tags from direct service identity.

        Returns:
            Dict[str, str]: Configured source tags merged with request-origin tags.
        """
        parameters = remove_empty_values(
            {"source": self.source, "source_info": self.source_info}
        )
        inherited_tags = usage_source_tags.get()
        parameters.update(inherited_tags)
        if include_origin and inherited_tags.get("source_info"):
            parameters["source_info_origin"] = "context"

        return parameters

    def to_billing_query_parameters(self) -> Optional[Dict[str, Any]]:
        """Extract the usage-billing query-string parameters.

        Spelled the same way on both API versions, so every endpoint can send
        them regardless of client mode.

        An active outbound forwarding-authority context (set by the usage
        decorator for a call it proved carries an authenticated opt-out) always
        wins over this object's own configuration: it forces `countinference`
        to `False` and supplies its own secret, so an explicit
        `count_inference=True` can never upgrade an authenticated suppression.
        With no such context, this object's own configuration is preserved
        exactly, unchanged - that is how an SDK caller's own explicit
        configuration keeps working.

        Returns:
            Optional[Dict[str, Any]]: The query parameters, or None if unset.
        """
        outbound_secret = outbound_service_secret.get()
        if outbound_secret is not None:
            return {"service_secret": outbound_secret, "countinference": False}
        query = remove_empty_values(
            {
                "service_secret": self.service_secret,
                "countinference": self.count_inference,
            }
        )
        return query or None

    def to_api_v1_query_parameters(self) -> Optional[Dict[str, Any]]:
        """Extract v1 API query-string parameters from the current configuration.

        Returns:
            Optional[Dict[str, Any]]: The query parameters, or None if unset.
        """
        return self.to_billing_query_parameters()

    def to_object_detection_parameters(self) -> Dict[str, Any]:
        """Convert the current configuration to object detection parameters.

        Returns:
            Dict[str, Any]: The object detection parameters.
        """
        parameters_specs = [
            ("disable_preproc_auto_orientation", "disable_preproc_auto_orient"),
            ("disable_preproc_contrast", "disable_preproc_contrast"),
            ("disable_preproc_grayscale", "disable_preproc_grayscale"),
            ("disable_preproc_static_crop", "disable_preproc_static_crop"),
            ("class_agnostic_nms", "class_agnostic_nms"),
            ("class_filter", "class_filter"),
            ("confidence_threshold", "confidence"),
            ("fix_batch_size", "fix_batch_size"),
            ("iou_threshold", "iou_threshold"),
            ("max_detections", "max_detections"),
            ("max_candidates", "max_candidates"),
            ("visualize_labels", "visualization_labels"),
            ("stroke_width", "visualization_stroke_width"),
            ("visualize_predictions", "visualize_predictions"),
            ("disable_active_learning", "disable_active_learning"),
            ("active_learning_target_dataset", "active_learning_target_dataset"),
            ("source", "source"),
            ("source_info", "source_info"),
        ]
        parameters = get_non_empty_attributes(
            source_object=self,
            specification=parameters_specs,
        )
        parameters.update(self.to_source_parameters())
        return parameters

    def to_keypoints_detection_parameters(self) -> Dict[str, Any]:
        """Convert the current configuration to keypoints detection parameters.

        Returns:
            Dict[str, Any]: The keypoints detection parameters.
        """
        parameters = self.to_object_detection_parameters()
        parameters["keypoint_confidence"] = self.keypoint_confidence_threshold
        return remove_empty_values(dictionary=parameters)

    def to_instance_segmentation_parameters(self) -> Dict[str, Any]:
        """Convert the current configuration to instance segmentation parameters.

        Returns:
            Dict[str, Any]: The instance segmentation parameters.
        """
        parameters = self.to_object_detection_parameters()
        parameters_specs = [
            ("mask_decode_mode", "mask_decode_mode"),
            ("tradeoff_factor", "tradeoff_factor"),
            ("allow_reduced_mask_resolution", "allow_reduced_mask_resolution"),
            ("response_mask_format", "response_mask_format"),
        ]
        for internal_name, external_name in parameters_specs:
            parameters[external_name] = getattr(self, internal_name)
        return remove_empty_values(dictionary=parameters)

    def to_classification_parameters(self) -> Dict[str, Any]:
        """Convert the current configuration to classification parameters.

        Returns:
            Dict[str, Any]: The classification parameters.
        """
        parameters_specs = [
            ("include_anomaly_map", "include_anomaly_map"),
            ("disable_preproc_auto_orientation", "disable_preproc_auto_orient"),
            ("disable_preproc_contrast", "disable_preproc_contrast"),
            ("disable_preproc_grayscale", "disable_preproc_grayscale"),
            ("disable_preproc_static_crop", "disable_preproc_static_crop"),
            ("confidence_threshold", "confidence"),
            ("visualize_predictions", "visualize_predictions"),
            ("stroke_width", "visualization_stroke_width"),
            ("disable_active_learning", "disable_active_learning"),
            ("source", "source"),
            ("source_info", "source_info"),
            ("active_learning_target_dataset", "active_learning_target_dataset"),
        ]
        parameters = get_non_empty_attributes(
            source_object=self,
            specification=parameters_specs,
        )
        parameters.update(self.to_source_parameters())
        return parameters

    def to_legacy_call_parameters(self) -> Dict[str, Any]:
        """Convert the current configuration to legacy call parameters.

        Billing fields are obtained through `to_billing_query_parameters()`
        rather than a second mapping of their own, so API v0 picks up the
        outbound forwarding-authority context the same way v1 does.

        Returns:
            Dict[str, Any]: The legacy call parameters.
        """
        parameters_specs = [
            ("confidence_threshold", "confidence"),
            ("keypoint_confidence_threshold", "keypoint_confidence"),
            ("format", "format"),
            ("visualize_labels", "labels"),
            ("mask_decode_mode", "mask_decode_mode"),
            ("tradeoff_factor", "tradeoff_factor"),
            ("allow_reduced_mask_resolution", "allow_reduced_mask_resolution"),
            ("max_detections", "max_detections"),
            ("iou_threshold", "overlap"),
            ("stroke_width", "stroke"),
            ("disable_preproc_auto_orientation", "disable_preproc_auto_orient"),
            ("disable_preproc_contrast", "disable_preproc_contrast"),
            ("disable_preproc_grayscale", "disable_preproc_grayscale"),
            ("disable_preproc_static_crop", "disable_preproc_static_crop"),
            ("disable_active_learning", "disable_active_learning"),
            ("active_learning_target_dataset", "active_learning_target_dataset"),
            ("source", "source"),
            ("source_info", "source_info"),
            ("response_mask_format", "response_mask_format"),
            # The legacy route reads it as a query parameter (see `legacy_infer_from_request`).
            ("include_anomaly_map", "include_anomaly_map"),
        ]
        parameters = get_non_empty_attributes(
            source_object=self,
            specification=parameters_specs,
        )
        billing_parameters = self.to_billing_query_parameters()
        if billing_parameters:
            parameters.update(billing_parameters)
        parameters.update(self.to_source_parameters(include_origin=True))
        return parameters


def get_non_empty_attributes(
    source_object: object, specification: List[Tuple[str, str]]
) -> Dict[str, Any]:
    """Get non-empty attributes from the source object.

    Args:
        source_object: The source object.
        specification: The specification of the attributes.

    Returns:
        Dict[str, Any]: The non-empty attributes.
    """
    attributes = {
        external_name: getattr(source_object, internal_name)
        for internal_name, external_name in specification
    }
    return remove_empty_values(dictionary=attributes)
