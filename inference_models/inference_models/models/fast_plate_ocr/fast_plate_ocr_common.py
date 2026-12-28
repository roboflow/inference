"""Backend-independent FastPlateOCR pre-processing, decoding and model base.

Pre-processing and decoding mirror the reference ``fast_plate_ocr`` package
(``fast_plate_ocr.core.process``) so every backend reads plates exactly like the
upstream ONNX Runtime recognizer given the same weights.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import yaml

from inference_models.entities import ColorFormat
from inference_models.errors import CorruptedModelPackageError, ModelInputError
from inference_models.logger import LOGGER
from inference_models.models.base.documents_parsing import TextOnlyOCRModel

PLATE_CONFIG_FILE = "plate_config.yaml"
PLATE_OUTPUT_NAME = "plate"
REGION_OUTPUT_NAME = "region"

_INPUT_ERROR_URL = (
    "https://inference-models.roboflow.com/errors/input-validation/#modelinputerror"
)
_CORRUPTED_PACKAGE_URL = "https://inference-models.roboflow.com/errors/model-loading/#corruptedmodelpackageerror"
_INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos4": cv2.INTER_LANCZOS4,
}
_COLOR_MODES = {"rgb", "grayscale"}

ImagesInput = Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]]


@dataclass(frozen=True)
class FastPlateOCRConfig:
    """Decoder and pre-processing settings from the upstream ``plate_config.yaml``.

    Attributes:
        max_plate_slots: Number of character slots (classification heads).
        alphabet: Characters in model class order, including ``pad_char``.
        pad_char: Character used to pad plates shorter than ``max_plate_slots``.
        img_height: Model input height.
        img_width: Model input width.
        keep_aspect_ratio: Whether crops are letterboxed instead of stretched.
        interpolation: OpenCV interpolation name used for resizing.
        image_color_mode: ``"rgb"`` or ``"grayscale"`` model input.
        padding_color: Letterbox colour, used only with ``keep_aspect_ratio``.
        plate_regions: Region labels in region-head class order, if any.
    """

    max_plate_slots: int
    alphabet: str
    pad_char: str
    img_height: int
    img_width: int
    keep_aspect_ratio: bool = False
    interpolation: str = "linear"
    image_color_mode: str = "grayscale"
    padding_color: Union[Tuple[int, int, int], int] = (114, 114, 114)
    plate_regions: Optional[Tuple[str, ...]] = None

    @property
    def num_channels(self) -> int:
        """Number of model input channels."""
        return 3 if self.image_color_mode == "rgb" else 1


@dataclass(frozen=True)
class FastPlateOCRRawOutput:
    """Raw FastPlateOCR heads, selected by output name.

    Attributes:
        plate: Per-slot character probabilities, reshapeable to
            ``(N, max_plate_slots, len(alphabet))``.
        region: Region probabilities ``(N, len(plate_regions))``, or ``None`` when
            the package has no usable region head.
    """

    plate: torch.Tensor
    region: Optional[torch.Tensor] = None


def load_plate_config(config_path: Union[str, Path]) -> FastPlateOCRConfig:
    """Parse and validate an upstream FastPlateOCR ``plate_config.yaml``.

    Args:
        config_path: Path to the YAML file shipped with the weights.

    Returns:
        Validated configuration.

    Raises:
        CorruptedModelPackageError: If the file is unreadable or inconsistent.
    """
    try:
        raw_config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        config = _build_plate_config(raw_config=raw_config)
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError) as error:
        raise CorruptedModelPackageError(
            message=f"Could not parse FastPlateOCR plate config {config_path}: {error}",
            help_url=_CORRUPTED_PACKAGE_URL,
        ) from error
    return config


def _build_plate_config(raw_config: Any) -> FastPlateOCRConfig:
    if not isinstance(raw_config, dict):
        raise ValueError("expected a mapping at the top level")
    regions = raw_config.get("plate_regions")
    padding_color = raw_config.get("padding_color", (114, 114, 114))
    if isinstance(padding_color, list):
        padding_color = tuple(int(value) for value in padding_color)
    config = FastPlateOCRConfig(
        max_plate_slots=int(raw_config["max_plate_slots"]),
        alphabet=str(raw_config["alphabet"]),
        pad_char=str(raw_config["pad_char"]),
        img_height=int(raw_config["img_height"]),
        img_width=int(raw_config["img_width"]),
        keep_aspect_ratio=bool(raw_config.get("keep_aspect_ratio", False)),
        interpolation=str(raw_config.get("interpolation", "linear")),
        image_color_mode=str(raw_config.get("image_color_mode", "grayscale")),
        padding_color=padding_color,
        plate_regions=tuple(str(region) for region in regions) if regions else None,
    )
    if config.max_plate_slots <= 0 or config.img_height <= 0 or config.img_width <= 0:
        raise ValueError("plate slots and image size must be positive")
    if len(config.pad_char) != 1 or config.pad_char not in config.alphabet:
        raise ValueError("pad_char must be a single character from the alphabet")
    if config.interpolation not in _INTERPOLATIONS:
        raise ValueError(f"unsupported interpolation {config.interpolation!r}")
    if config.image_color_mode not in _COLOR_MODES:
        raise ValueError(f"unsupported image_color_mode {config.image_color_mode!r}")
    if (
        config.image_color_mode == "rgb"
        and isinstance(config.padding_color, tuple)
        and len(config.padding_color) != 3
    ):
        raise ValueError("padding_color must have 3 values for RGB models")
    return config


def validate_io_shapes(
    input_shape: Sequence[Any],
    plate_shape: Sequence[Any],
    region_shape: Optional[Sequence[Any]],
    *,
    config: FastPlateOCRConfig,
) -> None:
    """Check graph or engine tensor shapes against the plate config.

    Dynamic dimensions (strings, ``None`` or negative values) are skipped.

    Args:
        input_shape: Model input shape, expected ``(N, H, W, C)``.
        plate_shape: Plate head shape, ``(N, slots, vocab)`` or ``(N, slots * vocab)``.
        region_shape: Region head shape ``(N, regions)``, or ``None`` when unused.
        config: Plate config shipped with the weights.

    Raises:
        CorruptedModelPackageError: If a static dimension contradicts the config.
    """
    expected_input = (config.img_height, config.img_width, config.num_channels)
    if len(input_shape) != 4 or not _dims_match(input_shape[1:], expected_input):
        raise CorruptedModelPackageError(
            message=f"FastPlateOCR expects NHWC input {('N',) + expected_input}, "
            f"model declares {tuple(input_shape)}.",
            help_url=_CORRUPTED_PACKAGE_URL,
        )
    plate_dims = list(plate_shape[1:])
    expected_plate_size = config.max_plate_slots * len(config.alphabet)
    if all(_is_static(dim) for dim in plate_dims) and (
        int(np.prod(plate_dims)) != expected_plate_size
    ):
        raise CorruptedModelPackageError(
            message=f"FastPlateOCR plate output {tuple(plate_shape)} does not match "
            f"{config.max_plate_slots} slots x {len(config.alphabet)} characters.",
            help_url=_CORRUPTED_PACKAGE_URL,
        )
    if region_shape is None or config.plate_regions is None:
        return None

    if len(region_shape) != 2 or not _dims_match(
        region_shape[1:], (len(config.plate_regions),)
    ):
        raise CorruptedModelPackageError(
            message=f"FastPlateOCR region output {tuple(region_shape)} does not match "
            f"{len(config.plate_regions)} configured plate regions.",
            help_url=_CORRUPTED_PACKAGE_URL,
        )
    return None


def _is_static(dim: Any) -> bool:
    return isinstance(dim, (int, np.integer)) and dim >= 0


def _dims_match(actual: Sequence[Any], expected: Sequence[int]) -> bool:
    if len(actual) != len(expected):
        return False
    return all(
        not _is_static(dim) or int(dim) == value for dim, value in zip(actual, expected)
    )


def select_output_names(
    output_names: Sequence[str],
    *,
    config: FastPlateOCRConfig,
) -> Tuple[str, Optional[str]]:
    """Pick the plate and region heads by name, like the upstream recognizer.

    Args:
        output_names: Output tensor names declared by the graph or engine.
        config: Plate config shipped with the weights.

    Returns:
        Plate output name and region output name (``None`` when the package has
        no region head or no region labels).
    """
    plate_name = PLATE_OUTPUT_NAME if PLATE_OUTPUT_NAME in output_names else None
    if plate_name is None and len(output_names) == 1:
        plate_name = output_names[0]
    if plate_name is None:
        raise CorruptedModelPackageError(
            message=f"FastPlateOCR model must expose a '{PLATE_OUTPUT_NAME}' output, "
            f"found {list(output_names)}.",
            help_url=_CORRUPTED_PACKAGE_URL,
        )
    has_region_output = REGION_OUTPUT_NAME in output_names
    if has_region_output and config.plate_regions:
        return plate_name, REGION_OUTPUT_NAME

    if has_region_output:
        LOGGER.warning(
            "FastPlateOCR model exports a 'region' output but the plate config has "
            "no region list. Region predictions are disabled."
        )
    elif config.plate_regions:
        LOGGER.warning(
            "FastPlateOCR plate config declares regions but the model has no "
            "'region' output. Region predictions are disabled."
        )
    return plate_name, None


def prepare_plate_batch(
    images: ImagesInput,
    *,
    config: FastPlateOCRConfig,
    input_color_format: Optional[ColorFormat] = None,
) -> np.ndarray:
    """Convert plate crops into the model's ``(N, H, W, C)`` ``uint8`` batch.

    Numpy inputs default to BGR and torch inputs to RGB, like sibling models;
    pass ``input_color_format`` to override. Numpy images are ``HW``, ``HWC`` or
    an ``NHWC`` batch; torch images are ``HW``, ``CHW`` or a ``BCHW`` batch.
    Floating-point pixels are read on the ``[0, 255]`` scale. Torch inputs are
    resized on the host with the same OpenCV call as numpy inputs, so every
    input type and backend sees identical pixels.

    Args:
        images: One crop, a batch, or a list of crops/batches.
        config: Plate config shipped with the weights.
        input_color_format: Channel order of three-channel inputs.

    Returns:
        Contiguous ``uint8`` batch ready for the model.

    Raises:
        ModelInputError: If inputs have an unsupported type, shape or size.
    """
    crops = [
        _to_model_color_mode(
            image=image,
            source_color_format=color_format,
            image_color_mode=config.image_color_mode,
        )
        for image, color_format in _iterate_hwc_images(
            images=images, input_color_format=input_color_format
        )
    ]
    resized = [resize_plate_image(crop, config=config) for crop in crops]
    if not resized:
        empty_batch = np.zeros(
            (0, config.img_height, config.img_width, config.num_channels),
            dtype=np.uint8,
        )
        return empty_batch

    batch = np.ascontiguousarray(np.stack(resized, axis=0))
    return batch


def resize_plate_image(image: np.ndarray, *, config: FastPlateOCRConfig) -> np.ndarray:
    """Resize one crop exactly like upstream ``fast_plate_ocr.core.process.resize_image``.

    Args:
        image: ``uint8`` crop, ``HW`` for grayscale or ``HWC`` RGB.
        config: Plate config shipped with the weights.

    Returns:
        Resized ``(H, W, C)`` crop.
    """
    interpolation = _INTERPOLATIONS[config.interpolation]
    if not config.keep_aspect_ratio:
        image = cv2.resize(
            image, (config.img_width, config.img_height), interpolation=interpolation
        )
    else:
        image = _letterbox(image=image, config=config, interpolation=interpolation)
    if image.ndim == 2:
        image = np.expand_dims(image, axis=-1)
    return image


def _letterbox(
    image: np.ndarray, config: FastPlateOCRConfig, interpolation: int
) -> np.ndarray:
    source_height, source_width = image.shape[:2]
    ratio = min(config.img_height / source_height, config.img_width / source_width)
    new_width, new_height = round(source_width * ratio), round(source_height * ratio)
    if (source_width, source_height) != (new_width, new_height):
        image = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    pad_width = (config.img_width - new_width) / 2
    pad_height = (config.img_height - new_height) / 2
    top, bottom = round(pad_height - 0.1), round(pad_height + 0.1)
    left, right = round(pad_width - 0.1), round(pad_width + 0.1)
    padding_color = config.padding_color
    if config.image_color_mode == "grayscale":
        border_color = (
            int(padding_color[0])
            if isinstance(padding_color, tuple)
            else int(padding_color)
        )
    elif isinstance(padding_color, tuple):
        border_color = tuple(int(value) for value in padding_color)
    else:
        border_color = (int(padding_color),) * 3
    padded = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=border_color,
    )
    return padded


def _iterate_hwc_images(
    images: ImagesInput,
    input_color_format: Optional[ColorFormat],
) -> List[Tuple[np.ndarray, ColorFormat]]:
    if isinstance(images, (np.ndarray, torch.Tensor)):
        images = [images]
    if not isinstance(images, (list, tuple)):
        raise ModelInputError(
            message="FastPlateOCR supports np.ndarray, torch.Tensor, or lists of those "
            f"inputs, got {type(images).__name__}.",
            help_url=_INPUT_ERROR_URL,
        )
    result = []
    for image in images:
        if isinstance(image, np.ndarray):
            color_format = input_color_format or "bgr"
            result.extend((crop, color_format) for crop in _split_numpy(image))
        elif isinstance(image, torch.Tensor):
            color_format = input_color_format or "rgb"
            result.extend((crop, color_format) for crop in _split_torch(image))
        else:
            raise ModelInputError(
                message="FastPlateOCR supports np.ndarray, torch.Tensor, or lists of "
                f"those inputs, got list element {type(image).__name__}.",
                help_url=_INPUT_ERROR_URL,
            )
    return result


def _split_numpy(image: np.ndarray) -> List[np.ndarray]:
    if image.ndim in (2, 3):
        return [image]
    if image.ndim == 4:
        return list(image)
    raise ModelInputError(
        message=f"FastPlateOCR expects numpy images as HW, HWC or NHWC, got shape {image.shape}.",
        help_url=_INPUT_ERROR_URL,
    )


def _split_torch(image: torch.Tensor) -> List[np.ndarray]:
    if image.ndim == 2:
        host_images = image.unsqueeze(0).unsqueeze(0)
    elif image.ndim == 3:
        host_images = image.unsqueeze(0)
    elif image.ndim == 4:
        host_images = image
    else:
        raise ModelInputError(
            message="FastPlateOCR expects torch images as HW, CHW or BCHW, "
            f"got shape {tuple(image.shape)}.",
            help_url=_INPUT_ERROR_URL,
        )
    host_images = host_images.detach().permute(0, 2, 3, 1).cpu().numpy()
    return list(host_images)


def _to_model_color_mode(
    image: np.ndarray,
    source_color_format: ColorFormat,
    image_color_mode: str,
) -> np.ndarray:
    image = _rescale_to_uint8(image=image)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image.ndim == 3 and image.shape[2] != 3:
        raise ModelInputError(
            message=f"FastPlateOCR expects 1 or 3 colour channels, got shape {image.shape}.",
            help_url=_INPUT_ERROR_URL,
        )
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ModelInputError(
            message=f"FastPlateOCR received an empty plate crop with shape {image.shape}.",
            help_url=_INPUT_ERROR_URL,
        )
    image = np.ascontiguousarray(image)
    if image_color_mode == "grayscale":
        if image.ndim == 2:
            return image
        conversion = (
            cv2.COLOR_BGR2GRAY if source_color_format == "bgr" else cv2.COLOR_RGB2GRAY
        )
        gray_image = cv2.cvtColor(image, conversion)
        return gray_image

    if image.ndim == 2:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return rgb_image
    if source_color_format == "bgr":
        image = np.ascontiguousarray(image[:, :, ::-1])
    return image


def _rescale_to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating):
        return np.clip(np.rint(image), 0, 255).astype(np.uint8)
    if np.issubdtype(image.dtype, np.integer) or image.dtype == np.bool_:
        return np.clip(image, 0, 255).astype(np.uint8)
    raise ModelInputError(
        message=f"FastPlateOCR does not support images of dtype {image.dtype}.",
        help_url=_INPUT_ERROR_URL,
    )


def decode_plates(
    plate_probs: np.ndarray,
    *,
    config: FastPlateOCRConfig,
    remove_pad_char: bool = True,
) -> Tuple[List[str], np.ndarray]:
    """Greedy-decode the plate head like upstream ``postprocess_output``.

    Takes the arg-max character per slot, keeps repeated characters, and strips
    only trailing pad characters when ``remove_pad_char`` is set.

    Args:
        plate_probs: Plate head output, reshapeable to ``(N, slots, vocab)``.
        config: Plate config shipped with the weights.
        remove_pad_char: Strip trailing ``pad_char`` from each plate.

    Returns:
        Decoded plates and per-slot max probabilities ``(N, slots)`` covering all
        slots, including stripped padding.
    """
    predictions = plate_probs.reshape(
        (-1, config.max_plate_slots, len(config.alphabet))
    )
    indices = np.argmax(predictions, axis=-1)
    alphabet = np.array(list(config.alphabet))
    plates = ["".join(characters) for characters in alphabet[indices].tolist()]
    if remove_pad_char:
        plates = [plate.rstrip(config.pad_char) for plate in plates]
    char_probs = np.max(predictions, axis=-1)
    return plates, char_probs


def build_plate_recognitions(
    plate_probs: np.ndarray,
    region_probs: Optional[np.ndarray],
    *,
    config: FastPlateOCRConfig,
    return_region: bool = False,
    return_confidence: bool = False,
    remove_pad_char: bool = True,
) -> List[Dict[str, Any]]:
    """Build JSON-ready plate readings, matching upstream ``PlatePrediction`` fields.

    Args:
        plate_probs: Plate head output, reshapeable to ``(N, slots, vocab)``.
        region_probs: Region head output ``(N, regions)``; required for regions.
        config: Plate config shipped with the weights.
        return_region: Fill ``region`` (and ``region_prob`` with confidence).
        return_confidence: Fill ``char_probs`` for every slot (and ``region_prob``).
        remove_pad_char: Strip trailing ``pad_char`` from ``result``.

    Returns:
        One dict per crop with ``result``, ``char_probs``, ``region`` and
        ``region_prob``. Unrequested fields are ``None``.

    Raises:
        ModelInputError: If regions are requested but the package has none.
    """
    plates, char_probs = decode_plates(
        plate_probs, config=config, remove_pad_char=remove_pad_char
    )
    regions: List[Optional[str]] = [None] * len(plates)
    region_confidences: List[Optional[float]] = [None] * len(plates)
    if return_region:
        if region_probs is None or config.plate_regions is None:
            raise ModelInputError(
                message="Region predictions were requested, but this FastPlateOCR "
                "package has no region head or region labels.",
                help_url=_INPUT_ERROR_URL,
            )
        region_indices = np.argmax(region_probs, axis=-1)
        regions = [config.plate_regions[index] for index in region_indices.tolist()]
        if return_confidence:
            region_confidences = region_probs[
                np.arange(region_probs.shape[0]), region_indices
            ].tolist()
    recognitions = [
        {
            "result": plate,
            "char_probs": char_probs[index].tolist() if return_confidence else None,
            "region": regions[index],
            "region_prob": region_confidences[index],
        }
        for index, plate in enumerate(plates)
    ]
    return recognitions


def empty_raw_output(
    config: FastPlateOCRConfig,
    *,
    has_region: bool,
    device: torch.device,
) -> FastPlateOCRRawOutput:
    """Return zero-length heads so empty batches never reach the runtime.

    Args:
        config: Plate config shipped with the weights.
        has_region: Whether the model exposes a usable region head.
        device: Device of the returned tensors.

    Returns:
        Raw output with batch size zero.
    """
    plate = torch.zeros(
        (0, config.max_plate_slots, len(config.alphabet)),
        dtype=torch.float32,
        device=device,
    )
    region = None
    if has_region and config.plate_regions is not None:
        region = torch.zeros(
            (0, len(config.plate_regions)), dtype=torch.float32, device=device
        )
    raw_output = FastPlateOCRRawOutput(plate=plate, region=region)
    return raw_output


def _to_host_float32(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(dtype=torch.float32).cpu().numpy()


class FastPlateOCRModel(TextOnlyOCRModel[torch.Tensor, FastPlateOCRRawOutput]):
    """Shared FastPlateOCR contract; backends implement loading and ``forward``.

    ``infer(images)`` returns one plate string per crop in input order.
    ``recognize_plates(images)`` returns the structured upstream fields.
    """

    _config: FastPlateOCRConfig
    _device: torch.device
    _region_output_name: Optional[str]

    @property
    def device(self) -> torch.device:
        """Device holding pre-processed inputs and raw outputs."""
        return self._device

    @property
    def plate_config(self) -> FastPlateOCRConfig:
        """Plate config shipped with the weights."""
        return self._config

    @property
    def has_region_head(self) -> bool:
        """Whether ``recognize_plates(..., return_region=True)`` is supported."""
        return self._region_output_name is not None

    def pre_process(
        self,
        images: ImagesInput,
        input_color_format: Optional[ColorFormat] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Resize crops into the model's ``uint8`` NHWC batch on the model device.

        Args:
            images: One crop, a batch, or a list of crops/batches.
            input_color_format: Channel order of three-channel inputs. Defaults to
                ``"bgr"`` for numpy and ``"rgb"`` for torch inputs.
            **kwargs: Ignored.

        Returns:
            Model input batch.
        """
        batch = prepare_plate_batch(
            images, config=self._config, input_color_format=input_color_format
        )
        model_input = self._batch_to_device(batch)
        return model_input

    def _batch_to_device(self, batch: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(batch).to(self._device)

    def post_process(
        self,
        model_results: FastPlateOCRRawOutput,
        remove_pad_char: bool = True,
        **kwargs,
    ) -> List[str]:
        """Decode plate strings in input order.

        Args:
            model_results: Raw heads from ``forward``.
            remove_pad_char: Strip trailing pad characters, as upstream does.
            **kwargs: Ignored.

        Returns:
            One plate string per crop.
        """
        plates, _ = decode_plates(
            _to_host_float32(model_results.plate),
            config=self._config,
            remove_pad_char=remove_pad_char,
        )
        return plates

    def recognize_plates(
        self,
        images: ImagesInput,
        *,
        return_region: bool = False,
        return_confidence: bool = False,
        remove_pad_char: bool = True,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Read plates with optional per-slot confidences and region.

        Args:
            images: One crop, a batch, or a list of crops/batches.
            return_region: Include the predicted ``region`` label.
            return_confidence: Include ``char_probs`` for all slots, including
                stripped padding, and ``region_prob`` when regions are requested.
            remove_pad_char: Strip trailing pad characters from ``result``.
            **kwargs: Passed to ``pre_process`` and ``forward``, e.g.
                ``input_color_format``.

        Returns:
            One dict per crop with keys ``result``, ``char_probs``, ``region`` and
            ``region_prob``; unrequested fields are ``None``.

        Raises:
            ModelInputError: If regions are requested but the package has none.
        """
        if return_region and not self.has_region_head:
            raise ModelInputError(
                message="Region predictions were requested, but this FastPlateOCR "
                "package has no region head or region labels.",
                help_url=_INPUT_ERROR_URL,
            )
        pre_processed_images = self.pre_process(images, **kwargs)
        model_results = self.forward(pre_processed_images, **kwargs)
        region_probs = None
        if model_results.region is not None:
            region_probs = _to_host_float32(model_results.region)
        recognitions = build_plate_recognitions(
            _to_host_float32(model_results.plate),
            region_probs,
            config=self._config,
            return_region=return_region,
            return_confidence=return_confidence,
            remove_pad_char=remove_pad_char,
        )
        return recognitions
