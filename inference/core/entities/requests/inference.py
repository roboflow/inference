from typing import Any, ClassVar, List, Literal, Optional, Union
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from inference.core import logger
from inference.core.entities.common import ApiKey, ModelID, ModelType
from inference_sdk.http.entities import Confidence


class BaseRequest(BaseModel):
    """Base request for inference.

    Attributes:
        id (str_): A unique request identifier.
        api_key (Optional[str]): Roboflow API Key that will be passed to the model during initialization for artifact retrieval.
        start (Optional[float]): start time of request
        disable_model_monitoring (Optional[bool]): If true, disables model monitoring for this request.
    """

    def __init__(self, **kwargs):
        kwargs["id"] = kwargs.get("id", str(uuid4()))
        super().__init__(**kwargs)

    model_config = ConfigDict(protected_namespaces=())
    id: str
    api_key: Optional[str] = ApiKey
    usage_billable: bool = True
    start: Optional[float] = None
    source: Optional[str] = None
    source_info: Optional[str] = None
    stream_pipeline_context_id: Optional[str] = Field(
        default=None,
        exclude=True,
        repr=False,
        description=(
            "Internal stream-pipeline frame pairing id. Not part of the public API."
        ),
    )
    disable_model_monitoring: Optional[bool] = Field(
        default=False, description="If true, disables model monitoring for this request"
    )


class InferenceRequest(BaseRequest):
    """Base request for inference.

    Attributes:
        model_id (str): A unique model identifier.
        model_type (Optional[str]): The type of the model, usually referring to what task the model performs.
    """

    model_id: Optional[str] = ModelID
    model_type: Optional[str] = ModelType


class InferenceRequestImage(BaseModel):
    """Image data for inference request.

    Attributes:
        type (str): The type of image data provided, one of 'url', 'base64', or 'numpy'.
        value (Optional[Any]): Image data corresponding to the image type.
    """

    type: str = Field(
        examples=["url"],
        description="The type of image data provided, one of 'url', 'base64', or 'numpy'",
    )
    value: Optional[Any] = Field(
        None,
        examples=["http://www.example-image-url.com"],
        description="Image data corresponding to the image type, if type = 'url' then value is a string containing the url of an image, else if type = 'base64' then value is a string containing base64 encoded image data, else if type = 'numpy' then value is binary numpy data serialized using pickle.dumps(); array should 3 dimensions, channels last, with values in the range [0,255].",
    )


class CVInferenceRequest(InferenceRequest):
    """Computer Vision inference request.

    Attributes:
        image (Union[List[InferenceRequestImage], InferenceRequestImage]): Image(s) for inference.
        disable_preproc_auto_orient (Optional[bool]): If true, the auto orient preprocessing step is disabled for this call. Default is False.
        disable_preproc_contrast (Optional[bool]): If true, the auto contrast preprocessing step is disabled for this call. Default is False.
        disable_preproc_grayscale (Optional[bool]): If true, the grayscale preprocessing step is disabled for this call. Default is False.
        disable_preproc_static_crop (Optional[bool]): If true, the static crop preprocessing step is disabled for this call. Default is False.
    """

    image: Union[List[InferenceRequestImage], InferenceRequestImage]
    disable_preproc_auto_orient: Optional[bool] = Field(
        default=False,
        description="If true, the auto orient preprocessing step is disabled for this call.",
    )
    disable_preproc_contrast: Optional[bool] = Field(
        default=False,
        description="If true, the auto contrast preprocessing step is disabled for this call.",
    )
    disable_preproc_grayscale: Optional[bool] = Field(
        default=False,
        description="If true, the grayscale preprocessing step is disabled for this call.",
    )
    disable_preproc_static_crop: Optional[bool] = Field(
        default=False,
        description="If true, the static crop preprocessing step is disabled for this call.",
    )


class FastPlateOCRInferenceRequest(BaseRequest):
    """Read one plate per crop with a global FastPlateOCR model."""

    model_id: Literal["fast-plate-ocr/xs-v2-global", "fast-plate-ocr/s-v2-global"]
    image: Union[List[InferenceRequestImage], InferenceRequestImage]
    return_region: bool = False
    return_confidence: bool = False
    remove_pad_char: bool = True


class DepthEstimationRequest(InferenceRequest):
    """Request for depth estimation.

    Attributes:
        image (Union[List[InferenceRequestImage], InferenceRequestImage]): Image(s) to be estimated.
        model_id (str): The model ID to use for depth estimation.
        depth_version_id (Optional[str]): The version ID of the depth estimation model.
        depth_map_format (Literal["json", "png16", "png8"]): Serialization format
            for the normalized depth map in the response.
    """

    image: Union[List[InferenceRequestImage], InferenceRequestImage]
    model_id: Optional[str] = Field(None)
    depth_version_id: Optional[str] = Field(
        default="small",
        examples=["small"],
        description="The version ID of the depth estimation model",
    )
    depth_map_format: Literal["json", "png16", "png8"] = Field(
        default="json",
        description="Serialization format for `normalized_depth` in the response: "
        "`json` (default, wire-compatible with older clients) returns the nested "
        "float list; `png16` returns a base64 16-bit grayscale PNG (quantization "
        "step 1/65535, typically >10x smaller payload - `inference_sdk` decodes "
        "it back to a numpy array when requested via `depth_map_format='png16'`); "
        "`png8` returns a base64 8-bit grayscale PNG (256 depth levels, roughly "
        "another order of magnitude smaller - fine for visualization/thresholding, "
        "lossy for geometric use).",
    )

    @model_validator(mode="after")
    def validate_model_id(self) -> "DepthEstimationRequest":
        """Derive the model ID after the depth version has been validated.

        Returns:
            The request with its explicit or derived model ID.
        """
        if (
            self.model_id is None
            and "depth_version_id" in self.model_fields_set
            and self.depth_version_id is not None
        ):
            self.model_id = f"depth-anything-v2/{self.depth_version_id}"
            # A derived ID is not an explicit body ID for path conflict checks.
            self.model_fields_set.discard("model_id")

        return self


class ObjectDetectionInferenceRequest(CVInferenceRequest):
    """Object Detection inference request.

    Attributes:
        class_agnostic_nms (Optional[bool]): If true, NMS is applied to all detections at once, if false, NMS is applied per class.
        class_filter (Optional[List[str]]): If provided, only predictions for the listed classes will be returned.
        confidence (Optional[float]): The confidence threshold used to filter out predictions.
        fix_batch_size (Optional[bool]): If true, the batch size will be fixed to the maximum batch size configured for this server.
        iou_threshold (Optional[float]): The IoU threshold that must be met for a box pair to be considered duplicate during NMS.
        max_detections (Optional[int]): The maximum number of detections that will be returned.
        max_candidates (Optional[int]): The maximum number of candidate detections passed to NMS.
        visualization_labels (Optional[bool]): If true, labels will be rendered on prediction visualizations.
        visualization_stroke_width (Optional[int]): The stroke width used when visualizing predictions.
        visualize_predictions (Optional[bool]): If true, the predictions will be drawn on the original image and returned as a base64 string.
    """

    class_agnostic_nms: Optional[bool] = Field(
        default=False,
        examples=[False],
        description="If true, NMS is applied to all detections at once, if false, NMS is applied per class",
    )
    class_filter: Optional[List[str]] = Field(
        default=None,
        examples=[["class-1", "class-2", "class-n"]],
        description="If provided, only predictions for the listed classes will be returned",
    )
    confidence: Confidence = Field(
        default=0.4,
        examples=[0.5, "best", "default"],
        description=(
            'Confidence threshold. "best" uses model-eval thresholds, '
            '"default" uses the model built-in, or pass a float.'
        ),
    )
    fix_batch_size: Optional[bool] = Field(
        default=False,
        examples=[False],
        description="If true, the batch size will be fixed to the maximum batch size configured for this server",
    )
    iou_threshold: Optional[float] = Field(
        default=0.3,
        examples=[0.5],
        description="The IoU threhsold that must be met for a box pair to be considered duplicate during NMS",
    )
    max_detections: Optional[int] = Field(
        default=300,
        examples=[300],
        description="The maximum number of detections that will be returned",
    )
    max_candidates: Optional[int] = Field(
        default=3000,
        description="The maximum number of candidate detections passed to NMS",
    )
    visualization_labels: Optional[bool] = Field(
        default=False,
        examples=[False],
        description="If true, labels will be rendered on prediction visualizations",
    )
    visualization_stroke_width: Optional[int] = Field(
        default=1,
        examples=[1],
        description="The stroke width used when visualizing predictions",
    )
    visualize_predictions: Optional[bool] = Field(
        default=False,
        examples=[False],
        description="If true, the predictions will be drawn on the original image and returned as a base64 string",
    )
    disable_active_learning: Optional[bool] = Field(
        default=False,
        examples=[False],
        description="If true, the predictions will be prevented from registration by Active Learning (if the functionality is enabled)",
    )
    active_learning_target_dataset: Optional[str] = Field(
        default=None,
        examples=["my_dataset"],
        description="Parameter to be used when Active Learning data registration should happen against different dataset than the one pointed by model_id",
    )


class KeypointsDetectionInferenceRequest(ObjectDetectionInferenceRequest):
    keypoint_confidence: Optional[float] = Field(
        default=0.0,
        examples=[0.5],
        description="The confidence threshold used to filter out non visible keypoints",
    )

    # TODO: drop this validator once model eval supports keypoint detection.
    @field_validator("confidence", mode="before")
    @classmethod
    def _reject_best_confidence(cls, value: Any) -> Any:
        if value == "best":
            raise ValueError(
                'confidence="best" is not supported for keypoint detection '
                "— model eval does not yet produce per-class thresholds for "
                'this task. Use a float or "default".'
            )
        return value


class InstanceSegmentationInferenceRequest(ObjectDetectionInferenceRequest):
    """Instance Segmentation inference request.

    Attributes:
        mask_decode_mode (Optional[str]): The mode used to decode instance segmentation masks, one of 'accurate', 'fast', 'tradeoff'.
        tradeoff_factor (Optional[float]): The amount to tradeoff between 0='fast' and 1='accurate'.
    """

    mask_decode_mode: Optional[str] = Field(
        default="accurate",
        examples=["accurate"],
        description="Mask decoding mode: 'accurate' (default), 'fast', or 'tradeoff'. "
        "On inference_models, accurate uses full-resolution masks, fast keeps the "
        "model mask grid, and tradeoff interpolates between those grids. Lower "
        "resolution factors do not guarantee smaller masks or lower end-to-end latency.",
    )
    tradeoff_factor: Optional[float] = Field(
        default=0.0,
        examples=[0.5],
        description="Factor in [0.0, 1.0], used only with mask_decode_mode='tradeoff'; "
        "defaults to 0.0. On inference_models, 0.0 selects the model mask grid and "
        "1.0 selects image resolution. Intermediate values interpolate mask-grid "
        "dimensions; the legacy backend uses a different interpolation schedule.",
    )
    allow_reduced_mask_resolution: bool = Field(
        default=False,
        examples=[True],
        description="Opt into mask_decode_mode and tradeoff_factor on the "
        "inference_models backend. Without this flag, masks stay at image "
        "resolution. With it, boxes, polygon points and RLE masks all use the "
        "selected mask grid, reported in image. original_image retains the input "
        "dimensions and mask_metadata maps output coordinates back to the input. The legacy "
        "backend retains its existing decoding behavior regardless of this flag.",
    )
    response_mask_format: Literal["polygon", "rle"] = Field(
        default="polygon",
        examples=["rle"],
        description="Requested output mask format - `polygon` is the default Roboflow format, which however is "
        "not capable representing certain shapes - RLE is compact and more standard representation, yet "
        "require special decoding on the caller side - currently supported in `opt-in` mode when server is "
        "running with `USE_INFERENCE_MODELS=True` - otherwise it's ignored. "
        "RLE size records the encoded mask grid. With allow_reduced_mask_resolution=True, "
        "both formats and bounding boxes use this grid, matching response image dimensions. "
        "original_image and mask_metadata provide the mapping to the input image.",
    )
    enforce_dense_masks_in_inference_models: Optional[bool] = Field(
        default=False,
        examples=[False],
        description="Flag to enforce dense masks in inference models. Such masks are faster than "
        "RLE but consume more memory which may be unstable in some cases. This flag cannot be tweaked "
        "when used on Roboflow serverless platform.",
    )


class SemanticSegmentationInferenceRequest(CVInferenceRequest):
    """Semantic Segmentation inference request.

    Attributes:
        response_mask_format (str): Format of the masks in the response, one of 'base64_png', 'numpy'.
    """

    def __init__(self, **kwargs):
        kwargs["model_type"] = "semantic-segmentation"
        super().__init__(**kwargs)

    confidence: Confidence = Field(
        default=0.4,
        examples=[0.5, "best", "default"],
        description=(
            'Confidence threshold. "best" uses model-eval thresholds, '
            '"default" uses the model built-in, or pass a float.'
        ),
    )
    response_mask_format: SkipJsonSchema[Literal["base64_png", "numpy"]] = Field(
        default="base64_png",
        examples=["base64_png"],
        description=(
            "[INTERNAL USE ONLY] Format of segmentation_mask / confidence_mask in the response. "
            "'base64_png' (default) returns base64-encoded PNG strings. "
            "'numpy' returns raw uint8 numpy arrays and is an in-process "
            "contract for callers like the workflows semantic segmentation "
            "block, skipping a full-resolution PNG encode/decode round-trip. "
            "Wire boundaries coerce 'numpy' back to 'base64_png' (see "
            "ensure_wire_safe_mask_format), and json-mode serialization of a "
            "'numpy' response encodes the masks to base64 PNG, so wire "
            "responses always carry strings."
        ),
    )


def ensure_wire_safe_mask_format(request: InferenceRequest) -> None:
    """Coerces the in-process-only 'numpy' mask format to 'base64_png'.

    This guard is load-bearing, not belt-and-braces: the server's wire
    boundaries (``orjson_response`` and the enterprise parallel
    ``write_response``) serialize with python-mode ``model_dump``/``dict``,
    where pydantic's ``when_used='json'`` field serializer does NOT run - a
    leaked ndarray mask would ship as a giant nested int array with a 200,
    not fail. Call this at every boundary that ultimately serializes the
    response for the wire. Safe to call with any request type.
    """
    if (
        isinstance(request, SemanticSegmentationInferenceRequest)
        and getattr(request, "response_mask_format", None) == "numpy"
    ):
        logger.warning(
            "response_mask_format='numpy' is an in-process contract; "
            "coercing to 'base64_png' for wire serialization"
        )
        request.response_mask_format = "base64_png"


class ClassificationInferenceRequest(CVInferenceRequest):
    """Classification inference request.

    Attributes:
        confidence (Optional[float]): The confidence threshold used to filter out predictions.
        visualization_stroke_width (Optional[int]): The stroke width used when visualizing predictions.
        visualize_predictions (Optional[bool]): If true, the predictions will be drawn on the original image and returned as a base64 string.
    """

    include_anomaly_map: bool = Field(
        default=False,
        description="Include a raw anomaly heatmap for FoundAD and PatchCore models",
    )

    def __init__(self, **kwargs):
        kwargs["model_type"] = "classification"
        super().__init__(**kwargs)

    confidence: Confidence = Field(
        default=0.4,
        examples=[0.5, "best", "default"],
        description=(
            'Confidence threshold. "best" uses model-eval thresholds, '
            '"default" uses the model built-in, or pass a float.'
        ),
    )
    visualization_stroke_width: Optional[int] = Field(
        default=1,
        examples=[1],
        description="The stroke width used when visualizing predictions",
    )
    visualize_predictions: Optional[bool] = Field(
        default=False,
        examples=[False],
        description="If true, the predictions will be drawn on the original image and returned as a base64 string",
    )
    disable_active_learning: Optional[bool] = Field(
        default=False,
        examples=[False],
        description="If true, the predictions will be prevented from registration by Active Learning (if the functionality is enabled)",
    )
    active_learning_target_dataset: Optional[str] = Field(
        default=None,
        examples=["my_dataset"],
        description="Parameter to be used when Active Learning data registration should happen against different dataset than the one pointed by model_id",
    )


class LMMInferenceRequest(CVInferenceRequest):
    visualize_predictions: ClassVar = False
    prompt: Optional[str] = Field(
        default=None,
        examples=["caption"],
        description="If set, use this prompt to guide the LMM",
    )
    enable_thinking: bool = Field(
        default=False,
        description="If true, enables thinking/reasoning mode for models that support it (e.g. Qwen3.5). The model's reasoning will be included in the response.",
    )
    max_new_tokens: Optional[int] = Field(
        default=None,
        description="Maximum number of tokens to generate. If not set, the model's default will be used.",
    )


def request_from_type(model_type, request_dict):
    """Reconstruct a task-specific request, preserving its identifier.

    Args:
        model_type: Canonical model task type.
        request_dict: Serialized inference request.

    Returns:
        The request model for the specified task.

    Raises:
        ValueError: If the task type is unsupported.
    """
    if model_type == "classification":
        request = ClassificationInferenceRequest(**request_dict)
    elif model_type == "instance-segmentation":
        request = InstanceSegmentationInferenceRequest(**request_dict)
    elif model_type == "object-detection":
        request = ObjectDetectionInferenceRequest(**request_dict)
    elif model_type == "oriented-object-detection":
        request = OrientedObjectDetectionInferenceRequest(**request_dict)
    elif model_type == "semantic-segmentation":
        request = SemanticSegmentationInferenceRequest(**request_dict)
    else:
        raise ValueError(f"Unknown task type {model_type}")
    request.id = request_dict.get("id", request.id)
    return request


class OrientedObjectDetectionInferenceRequest(ObjectDetectionInferenceRequest):
    """Run a native OBB model using numeric confidence and shared image fields."""

    confidence: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Minimum sigmoid class confidence for native OBB.",
    )
    disable_active_learning: bool = Field(
        default=True,
        description="Native OBB writeback requires a compatible platform adapter.",
    )
