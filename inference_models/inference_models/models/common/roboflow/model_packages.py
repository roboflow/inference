from collections import namedtuple
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Dict, List, Literal, Optional, Set, Tuple, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    StrictBool,
    ValidationError,
    model_serializer,
    model_validator,
)

from inference_models.errors import (
    CorruptedModelPackageError,
    ModelPackageRestrictedError,
)
from inference_models.logger import LOGGER
from inference_models.utils.file_system import read_json, stream_file_lines


def parse_class_names_file(class_names_path: str) -> List[str]:
    try:
        result = list(stream_file_lines(path=class_names_path))
        if not result:
            raise ValueError("Empty class list")
        return result
    except (OSError, ValueError) as error:
        raise CorruptedModelPackageError(
            message=f"Could not decode file which is supposed to provide list of model class names. Error: {error}."
            f"If you created model package manually, please verify its consistency in docs. In case that the "
            f"weights are hosted on the Roboflow platform - contact support.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
        ) from error


PADDING_VALUES_MAPPING = {
    "black edges": 0,
    "grey edges": 127,
    "white edges": 255,
}
StaticCropOffset = namedtuple(
    "StaticCropOffset",
    [
        "offset_x",
        "offset_y",
        "crop_width",
        "crop_height",
    ],
)
PreProcessingMetadata = namedtuple(
    "PreProcessingMetadata",
    [
        "pad_left",
        "pad_top",
        "pad_right",
        "pad_bottom",
        "original_size",
        "size_after_pre_processing",
        "inference_size",
        "scale_width",
        "scale_height",
        "static_crop_offset",
        "nonsquare_intermediate_size",
    ],
    defaults=[None],
)


def parse_key_points_metadata(
    key_points_metadata_path: str,
    classes_re_mapping=None,
) -> Tuple[List[List[str]], List[List[Tuple[int, int]]]]:
    try:
        parsed_config = read_json(path=key_points_metadata_path)
        if not isinstance(parsed_config, list):
            raise ValueError(
                "config should contain list of key points descriptions for each instance"
            )
        if classes_re_mapping is not None:
            class_names = [None] * len(classes_re_mapping.remaining_class_ids)
            skeletons = [None] * len(classes_re_mapping.remaining_class_ids)
        else:
            class_names: List[Optional[List[str]]] = [None] * len(parsed_config)
            skeletons: List[Optional[List[Tuple[int, int]]]] = [None] * len(
                parsed_config
            )

        for instance_key_point_description in parsed_config:
            if "object_class_id" not in instance_key_point_description:
                raise ValueError(
                    "instance key point description lack 'object_class_id' key"
                )
            object_class_id: int = instance_key_point_description["object_class_id"]

            if classes_re_mapping is not None:
                object_class_id = int(classes_re_mapping.class_mapping[object_class_id])

                if object_class_id == -1:
                    continue

            if not 0 <= object_class_id < len(class_names):
                raise ValueError("`object_class_id` field point invalid class")

            if "keypoints" not in instance_key_point_description:
                raise ValueError(
                    f"`keypoints` field not available in config for class with id {object_class_id}"
                )

            class_names[object_class_id] = _retrieve_key_points_names(
                key_points=instance_key_point_description["keypoints"],
            )
            key_points_count = len(class_names[object_class_id])

            if "edges" not in instance_key_point_description:
                raise ValueError(
                    f"`edges` field not available in config for class with id {object_class_id}"
                )
            skeletons[object_class_id] = _retrieve_skeleton(
                edges=instance_key_point_description["edges"],
                key_points_count=key_points_count,
            )
        if any(e is None for e in class_names):
            raise ValueError(
                "config does not provide metadata describing each instance key points"
            )
        if any(e is None for e in skeletons):
            raise ValueError(
                "config does not provide metadata describing each instance skeleton"
            )
        return class_names, skeletons
    except (IOError, OSError, ValueError) as error:
        raise CorruptedModelPackageError(
            message=f"Key points config file is malformed: "
            f"{error}. In case that the package is "
            f"hosted on the Roboflow platform - contact support. If you created model package manually, please "
            f"verify its consistency in docs.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
        ) from error


def _retrieve_key_points_names(key_points: dict) -> List[str]:
    key_points_dump = sorted(
        [(int(k), v) for k, v in key_points.items()],
        key=lambda e: e[0],
    )
    return [e[1] for e in key_points_dump]


def _retrieve_skeleton(
    edges: List[dict], key_points_count: int
) -> List[Tuple[int, int]]:
    result = []
    for edge in edges:
        if not isinstance(edge, dict) or "from" not in edge or "to" not in edge:
            raise ValueError(
                "skeleton edge malformed - invalid format or lack of required keys"
            )
        start = edge["from"]
        end = edge["to"]
        if not 0 <= start < key_points_count or not 0 <= end < key_points_count:
            raise ValueError(
                "skeleton edge malformed - identifier of skeleton edge end is out of allowed range determined by "
                "the number of key points in the skeleton"
            )
        result.append((edge["from"], edge["to"]))
    return result


@dataclass
class TRTConfig:
    static_batch_size: Optional[int]
    dynamic_batch_size_min: Optional[int]
    dynamic_batch_size_opt: Optional[int]
    dynamic_batch_size_max: Optional[int]


def parse_trt_config(config_path: str) -> TRTConfig:
    try:
        parsed_config = read_json(path=config_path)
        if not isinstance(parsed_config, dict):
            raise ValueError(
                f"Expected config format is dict, found {type(parsed_config)} instead"
            )
        config = TRTConfig(
            static_batch_size=parsed_config.get("static_batch_size"),
            dynamic_batch_size_min=parsed_config.get("dynamic_batch_size_min"),
            dynamic_batch_size_opt=parsed_config.get("dynamic_batch_size_opt"),
            dynamic_batch_size_max=parsed_config.get("dynamic_batch_size_max"),
        )
        if config.static_batch_size is not None:
            if config.static_batch_size <= 0:
                raise ValueError(
                    f"invalid static batch size - {config.static_batch_size}"
                )
            return config
        if (
            config.dynamic_batch_size_min is None
            or config.dynamic_batch_size_opt is None
            or config.dynamic_batch_size_max is None
        ):
            raise ValueError(
                "configuration does not provide information about boundaries for dynamic batch size"
            )
        if (
            config.dynamic_batch_size_min <= 0
            or config.dynamic_batch_size_max < config.dynamic_batch_size_min
            or config.dynamic_batch_size_opt < config.dynamic_batch_size_min
            or config.dynamic_batch_size_opt > config.dynamic_batch_size_max
        ):
            raise ValueError(f"invalid dynamic batch size")
        return config
    except (IOError, OSError, ValueError) as error:
        raise CorruptedModelPackageError(
            message=f"TRT config file of the model package is malformed: "
            f"{error}. In case that the package is "
            f"hosted on the Roboflow platform - contact support. If you created model package manually, please "
            f"verify its consistency in docs.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
        ) from error


class AutoOrient(BaseModel):
    enabled: bool


class StaticCrop(BaseModel):
    enabled: bool
    x_min: int
    x_max: int
    y_min: int
    y_max: int


class ContrastType(str, Enum):
    ADAPTIVE_EQUALIZATION = "Adaptive Equalization"
    CONTRAST_STRETCHING = "Contrast Stretching"
    HISTOGRAM_EQUALIZATION = "Histogram Equalization"


class Contrast(BaseModel):
    enabled: bool
    type: ContrastType


class Grayscale(BaseModel):
    enabled: bool


class ImagePreProcessing(BaseModel):
    auto_orient: Optional[AutoOrient] = Field(alias="auto-orient", default=None)
    static_crop: Optional[StaticCrop] = Field(alias="static-crop", default=None)
    contrast: Optional[Contrast] = Field(default=None)
    grayscale: Optional[Grayscale] = Field(default=None)


class TrainingInputSize(BaseModel):
    height: int
    width: int


class DivisiblePadding(BaseModel):
    type: Literal["pad-to-be-divisible"]
    value: int


class AnySizePadding(BaseModel):
    type: Literal["any-size"]


class ColorMode(str, Enum):
    BGR = "bgr"
    RGB = "rgb"


class ResizeMode(str, Enum):
    STRETCH_TO = "stretch"
    LETTERBOX = "letterbox"
    CENTER_CROP = "center-crop"
    FIT_LONGER_EDGE = "fit-longer-edge"
    LETTERBOX_REFLECT_EDGES = "letterbox-reflect-edges"


Number = Union[int, float]


class NetworkInputDefinition(BaseModel):
    # A model that accepts any input size (a VLM whose processor sizes images itself) has
    # no training size to declare; the trainers ship none for versions without a resize.
    training_input_size: Optional[TrainingInputSize] = Field(default=None)
    dataset_version_resize_dimensions: Optional[TrainingInputSize] = Field(default=None)
    dynamic_spatial_size_supported: bool
    dynamic_spatial_size_mode: Optional[Union[DivisiblePadding, AnySizePadding]] = (
        Field(discriminator="type", default=None)
    )
    color_mode: ColorMode
    resize_mode: ResizeMode
    padding_value: Optional[int] = Field(default=None)
    input_channels: int
    scaling_factor: Optional[Number] = Field(default=None)
    normalization: Optional[Tuple[List[Number], List[Number]]] = Field(default=None)
    # Antialias a stretch that makes the image smaller, as PIL-based trainers do.
    antialias_stretch_shrink: bool = Field(default=False)

    @model_serializer(mode="wrap")
    def _leave_out_disabled_antialiasing(self, handler):
        # Embedding space ids hash this dump: an unused option must not change them.
        dumped = handler(self)
        if not self.antialias_stretch_shrink:
            dumped.pop("antialias_stretch_shrink", None)
        return dumped

    @model_validator(mode="after")
    def _training_input_size_may_only_be_omitted_for_any_size_models(self):
        accepts_any_size = self.dynamic_spatial_size_supported and isinstance(
            self.dynamic_spatial_size_mode, AnySizePadding
        )
        if self.training_input_size is None and not accepts_any_size:
            raise ValueError(
                "network_input.training_input_size may only be omitted for models that "
                "accept any input size (dynamic_spatial_size_supported with an any-size "
                "dynamic_spatial_size_mode)"
            )
        return self


class ForwardPassConfiguration(BaseModel):
    static_batch_size: Optional[int] = Field(default=None)
    max_dynamic_batch_size: Optional[int] = Field(default=None)


class FusedNMSParameters(BaseModel):
    max_detections: int
    confidence_threshold: float
    iou_threshold: float
    class_agnostic: int


class NMSPostProcessing(BaseModel):
    type: Literal["nms"]
    fused: bool
    nms_parameters: Optional[FusedNMSParameters] = Field(default=None)


class SigmoidPostProcessing(BaseModel):
    type: Literal["sigmoid"]
    fused: bool


class SoftMaxPostProcessing(BaseModel):
    type: Literal["softmax"]
    fused: bool


ImagePreProcessingValidator = BeforeValidator(
    lambda value: value if value is not None else ImagePreProcessing()
)


class ClassNameRemoval(BaseModel):
    type: Literal["class_name_removal"]
    class_name: str


class OrientedBoxesConfig(BaseModel):
    """Oriented-box semantics frozen with the package at training time."""

    class_heading: Dict[str, StrictBool]


class InferenceConfig(BaseModel):
    image_pre_processing: Annotated[ImagePreProcessing, ImagePreProcessingValidator] = (
        Field(default_factory=lambda: ImagePreProcessing())
    )
    network_input: NetworkInputDefinition
    forward_pass: ForwardPassConfiguration = Field(
        default_factory=lambda: ForwardPassConfiguration()
    )
    post_processing: Optional[
        Union[NMSPostProcessing, SoftMaxPostProcessing, SigmoidPostProcessing]
    ] = Field(default=None, discriminator="type")
    model_initialization: Optional[dict] = Field(default=None)
    class_names_operations: Optional[
        List[Annotated[Union[ClassNameRemoval], Field(discriminator="type")]]
    ] = Field(default=None)
    oriented_boxes: Optional[OrientedBoxesConfig] = Field(default=None)


def parse_inference_config(
    config_path: str,
    allowed_resize_modes: Set[ResizeMode],
    implicit_resize_mode_substitutions: Optional[
        Dict[ResizeMode, Tuple[ResizeMode, Optional[int], Optional[str]]]
    ] = None,
    max_allowed_input_size: Optional[Union[int, Tuple[int, int]]] = None,
    antialias_stretch_shrink: bool = False,
) -> InferenceConfig:
    """Load and validate a Roboflow model package inference configuration.

    Args:
        config_path: Path to the package's inference configuration JSON file.
        allowed_resize_modes: Resize modes supported by the model implementation.
        implicit_resize_mode_substitutions: Optional mapping from package resize
            modes to supported substitutes, padding values, and warning messages.
        max_allowed_input_size: Optional environment limit for training input
            height and width, or a single limit for both dimensions.
        antialias_stretch_shrink: Antialias shrinks for a package that declares
            the stretch resize mode, even if the package does not ask for it.

    Returns:
        The validated inference configuration.

    Raises:
        CorruptedModelPackageError: If the file cannot be read, is malformed, or
            declares an unsupported resize mode.
        ModelPackageRestrictedError: If the package's declared input size cannot
            be safely checked against the configured environment limit.
    """
    try:
        decoded_config = read_json(path=config_path)
        if not isinstance(decoded_config, dict):
            raise ValueError(
                f"Expected config format is dict, found {type(decoded_config)} instead"
            )
    except (IOError, OSError, ValueError) as error:
        raise CorruptedModelPackageError(
            message=f"Inference config file of the model package is malformed: "
            f"{error}. In case that the package is "
            f"hosted on the Roboflow platform - contact support. If you created model package manually, please "
            f"verify its consistency in docs.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
        ) from error
    try:
        parsed_config = InferenceConfig.model_validate(decoded_config)
    except ValidationError as error:
        raise CorruptedModelPackageError(
            message=f"Could not parse the inference config from the model package.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
        ) from error
    if (
        antialias_stretch_shrink
        and parsed_config.network_input.resize_mode is ResizeMode.STRETCH_TO
    ):
        parsed_config.network_input.antialias_stretch_shrink = True
    if implicit_resize_mode_substitutions is None:
        implicit_resize_mode_substitutions = {}
    if parsed_config.network_input.resize_mode in implicit_resize_mode_substitutions:
        substitution, padding, reason = implicit_resize_mode_substitutions[
            parsed_config.network_input.resize_mode
        ]
        if reason is not None:
            LOGGER.warning(reason)
        parsed_config.network_input.resize_mode = substitution
        parsed_config.network_input.padding_value = padding
    if parsed_config.network_input.resize_mode not in allowed_resize_modes:
        allowed_resize_modes_str = ", ".join([e.value for e in allowed_resize_modes])
        raise CorruptedModelPackageError(
            message=f"Inference configuration shipped with model package defines input resize "
            f"{parsed_config.network_input.resize_mode} which is not supported by the model implementation. "
            f"Config defines: {parsed_config.network_input.resize_mode.value}, but the allowed values are: "
            f"{allowed_resize_modes_str}.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror",
        )
    ensure_input_size_within_limit(
        inference_config=parsed_config,
        max_allowed_input_size=max_allowed_input_size,
    )
    return parsed_config


def ensure_input_size_within_limit(
    inference_config: InferenceConfig,
    max_allowed_input_size: Optional[Union[int, Tuple[int, int]]],
) -> None:
    """Reject an inference config whose training input size exceeds the environment's limit.

    Args:
        inference_config (InferenceConfig): Parsed inference config to check.
        max_allowed_input_size (int | tuple[int, int], optional): Limit for training input
            height and width, or a single limit for both dimensions. None disables the check.

    Raises:
        ModelPackageRestrictedError: If the config's input size exceeds the limit, or the
            config declares no training input size while a limit is set.
    """
    if max_allowed_input_size is None:
        return None

    if isinstance(max_allowed_input_size, int):
        max_allowed_input_size = (max_allowed_input_size, max_allowed_input_size)
    training_input_size = inference_config.network_input.training_input_size
    if training_input_size is None:
        raise ModelPackageRestrictedError(
            message="Configuration of runtime environment limits model input "
            f"size to {max_allowed_input_size}, but the model package does not "
            "declare a training input size that can be validated against that "
            "limit.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#modelpackagerestrictederror",
        )

    if (
        training_input_size.height > max_allowed_input_size[0]
        or training_input_size.width > max_allowed_input_size[1]
    ):
        raise ModelPackageRestrictedError(
            message="Configuration of runtime environment prevents packages with input size larger than "
            f"{max_allowed_input_size} from being loaded. Package attempted to be loaded define "
            f"input size ({training_input_size.height}, {training_input_size.width}). "
            f"Running locally, verify configuration of your environment. If you see this error running "
            f"on Roboflow platform - contact support.",
            help_url="https://inference-models.roboflow.com/errors/model-loading/#modelpackagerestrictederror",
        )


def align_training_input_size_with_model(
    inference_config: InferenceConfig,
    model_input_height: int,
    model_input_width: int,
) -> InferenceConfig:
    """Use the model's own static input size when the package's inference config declares another one.

    Some registered packages carry an ``inference_config.json`` whose training input size does not match
    the exported weights, and pre-processing to the configured size then fails every call. The weights
    are authoritative for models whose outputs are relative to the input (such as RF-DETR), so
    pre-processing to the size the model takes gives correct results. The model's input is static, so
    spatial size overrides are disabled as well.

    Args:
        inference_config (InferenceConfig): The package's parsed inference config.
        model_input_height (int): Input height the exported model takes.
        model_input_width (int): Input width the exported model takes.

    Returns:
        InferenceConfig: ``inference_config`` itself when it already declares the model's static input
        size, otherwise a copy that does.
    """
    network_input = inference_config.network_input
    size = network_input.training_input_size
    size_matches = size is not None and (size.height, size.width) == (
        model_input_height,
        model_input_width,
    )
    if size_matches and not network_input.dynamic_spatial_size_supported:
        return inference_config

    if size is not None and not size_matches:
        LOGGER.warning(
            "Model takes %sx%s input, but the package's inference_config.json declares %sx%s; using the "
            "model's input size.",
            model_input_width,
            model_input_height,
            size.width,
            size.height,
        )
    aligned_network_input = network_input.model_copy(
        update={
            "training_input_size": TrainingInputSize(
                height=model_input_height, width=model_input_width
            ),
            "dynamic_spatial_size_supported": False,
            "dynamic_spatial_size_mode": None,
        }
    )
    aligned_config = inference_config.model_copy(
        update={"network_input": aligned_network_input}
    )

    return aligned_config
