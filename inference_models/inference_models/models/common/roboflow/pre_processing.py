import math
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import PIL
import torch
from PIL.Image import Image
from skimage import exposure
from torchvision.transforms import functional

from inference_models.configuration import INFERENCE_MODELS_TENSOR_RESIZE_MATCH_OPENCV
from inference_models.entities import ColorFormat, ImageDimensions
from inference_models.errors import ModelInputError, ModelRuntimeError
from inference_models.logger import LOGGER
from inference_models.models.auto_loaders.entities import PreProcessingOverrides
from inference_models.models.common.roboflow.model_packages import (
    AnySizePadding,
    ColorMode,
    ContrastType,
    DivisiblePadding,
    ImagePreProcessing,
    NetworkInputDefinition,
    PreProcessingMetadata,
    ResizeMode,
    StaticCrop,
    StaticCropOffset,
)
from inference_models.models.common.roboflow.opencv_resize import (
    resize_uint8_tensor_like_opencv,
)


def pre_process_network_input(
    images: Union[np.ndarray, torch.Tensor, List[np.ndarray], List[torch.Tensor]],
    image_pre_processing: ImagePreProcessing,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_format: Optional[ColorFormat] = None,
    image_size_wh: Optional[Union[int, Tuple[int, int]]] = None,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    """Pre-process model images into a dense tensor batch.

    Args:
        images: A single image, dense tensor batch, or list of images.
        image_pre_processing: Roboflow preprocessing operations to apply.
        network_input: Model input sizing and color configuration.
        target_device: Device on which the processed tensor should reside.
        input_color_format: Color format of the supplied images, when known.
        image_size_wh: Optional requested output size as width and height.
        pre_processing_overrides: Per-request preprocessing overrides.

    Returns:
        A dense ``B x C x H x W`` tensor and matching preprocessing metadata.

    Raises:
        ModelInputError: If the input is unsupported, empty, or produces images
            with dimensions that cannot be represented in a dense tensor.
        ModelRuntimeError: If the model's preprocessing configuration is not
            supported.
    """
    if network_input.input_channels != 3:
        raise ModelRuntimeError(
            message=f"`inference` currently does not support Roboflow pre-processing for model inputs with "
            f"channels numbers different than 3. Let us know if you need this feature.",
            help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
        )
    input_color_mode = None
    if input_color_format is not None:
        input_color_mode = ColorMode(input_color_format)
    if isinstance(image_size_wh, (int, float)):
        image_size_wh = int(image_size_wh), int(image_size_wh)
    if isinstance(images, np.ndarray):
        return pre_process_numpy_image(
            image=images,
            image_pre_processing=image_pre_processing,
            network_input=network_input,
            target_device=target_device,
            input_color_mode=input_color_mode,
            image_size_wh=image_size_wh,
            pre_processing_overrides=pre_processing_overrides,
        )
    if isinstance(images, torch.Tensor):
        return pre_process_images_tensor(
            images=images,
            image_pre_processing=image_pre_processing,
            network_input=network_input,
            input_color_mode=input_color_mode,
            target_device=target_device,
            image_size_wh=image_size_wh,
            pre_processing_overrides=pre_processing_overrides,
        )
    if not isinstance(images, list):
        raise ModelInputError(
            message="Pre-processing supports only np.array or torch.Tensor or list of above.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )
    if not len(images):
        raise ModelInputError(
            message="Detected empty input to the model",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )
    if network_input.resize_mode is ResizeMode.FIT_LONGER_EDGE:
        raise ModelRuntimeError(
            message="Model input resize type (fit-longer-edge) cannot be applied equally for "
            "all input batch elements arbitrarily - this type of model does not support input batches.",
            help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
        )
    if network_input.training_input_size is None:
        processed_images, metadata = pre_process_network_input_to_image_list(
            images=images,
            image_pre_processing=image_pre_processing,
            network_input=network_input,
            target_device=target_device,
            input_color_format=input_color_format,
            image_size_wh=image_size_wh,
            pre_processing_overrides=pre_processing_overrides,
        )
        image_shapes = {tuple(image.shape) for image in processed_images}
        if len(image_shapes) != 1:
            raise ModelInputError(
                message="Pre-processing produced images with different spatial "
                "dimensions, which cannot be represented as a dense tensor batch. "
                "Use `pre_process_network_input_to_image_list` for models that "
                "accept variable-size image lists.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )

        dense_batch = torch.stack(processed_images, dim=0).contiguous()

        return dense_batch, metadata
    if isinstance(images[0], np.ndarray):
        return pre_process_numpy_images_list(
            images=images,
            image_pre_processing=image_pre_processing,
            network_input=network_input,
            input_color_mode=input_color_mode,
            target_device=target_device,
            image_size_wh=image_size_wh,
            pre_processing_overrides=pre_processing_overrides,
        )
    if isinstance(images[0], torch.Tensor):
        return pre_process_images_tensor_list(
            images=images,
            image_pre_processing=image_pre_processing,
            network_input=network_input,
            input_color_mode=input_color_mode,
            target_device=target_device,
            image_size_wh=image_size_wh,
            pre_processing_overrides=pre_processing_overrides,
        )
    raise ModelInputError(
        message=f"Detected unknown input batch element: {type(images[0])}",
        help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
    )


def pre_process_network_input_to_image_list(
    images: Union[np.ndarray, torch.Tensor, List[np.ndarray], List[torch.Tensor]],
    *,
    image_pre_processing: ImagePreProcessing,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_format: Optional[ColorFormat] = None,
    image_size_wh: Optional[Union[int, Tuple[int, int]]] = None,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
) -> Tuple[List[torch.Tensor], List[PreProcessingMetadata]]:
    """Pre-process images for a model that accepts an image tensor list.

    Fixed-size configurations and uniform four-dimensional tensor batches use
    the established dense preprocessing path. Ragged any-size inputs are
    processed separately so each image can retain its own post-processing
    dimensions.

    Args:
        images: A single image, dense tensor batch, or list of images.
        image_pre_processing: Roboflow preprocessing operations to apply.
        network_input: Model input sizing and color configuration.
        target_device: Device on which the processed tensors should reside.
        input_color_format: Color format of the supplied images, when known.
        image_size_wh: Optional requested output size as width and height.
        pre_processing_overrides: Per-request preprocessing overrides.

    Returns:
        Processed ``C x H x W`` tensors and matching preprocessing metadata.

    Raises:
        ModelInputError: If the input is an empty list or has an unsupported type.
    """
    is_dense_tensor_batch = isinstance(images, torch.Tensor) and images.ndim == 4
    if network_input.training_input_size is not None or is_dense_tensor_batch:
        dense_batch, metadata = pre_process_network_input(
            images=images,
            image_pre_processing=image_pre_processing,
            network_input=network_input,
            target_device=target_device,
            input_color_format=input_color_format,
            image_size_wh=image_size_wh,
            pre_processing_overrides=pre_processing_overrides,
        )
        processed_images = list(dense_batch.unbind(dim=0))

        return processed_images, metadata

    if isinstance(images, torch.Tensor) and images.ndim == 4:
        individual_images = [image for image in images]
    elif isinstance(images, list):
        individual_images = images
    else:
        individual_images = [images]

    if not individual_images:
        raise ModelInputError(
            message="Detected empty input to the model",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )

    processed_images, result_metadata = [], []
    for image in individual_images:
        dense_image, metadata = pre_process_network_input(
            images=image,
            image_pre_processing=image_pre_processing,
            network_input=network_input,
            target_device=target_device,
            input_color_format=input_color_format,
            image_size_wh=image_size_wh,
            pre_processing_overrides=pre_processing_overrides,
        )
        processed_images.append(dense_image[0])
        result_metadata.extend(metadata)

    return processed_images, result_metadata


def resolve_target_dimensions(
    network_input: NetworkInputDefinition,
    image_size_wh: Optional[Tuple[int, int]],
    fallback_size_wh: Tuple[int, int],
) -> Tuple[int, int]:
    """Resolve the width and height at which an input is prepared.

    A model that accepts any input size may ship no training_input_size (a VLM
    fine-tuned on a version without a resize); its images keep their own size
    unless one is requested.

    Args:
        network_input: Model input sizing configuration.
        image_size_wh: Explicitly requested width and height, when supplied.
        fallback_size_wh: Post-preprocessing width and height to preserve for an
            any-size model when no explicit size is requested.

    Returns:
        The target width and height for geometric input preparation.

    Raises:
        ModelRuntimeError: If a requested dynamic-size mode is unsupported.
    """
    if network_input.training_input_size is None:
        return image_size_wh if image_size_wh is not None else fallback_size_wh
    target_dimensions = (
        network_input.training_input_size.width,
        network_input.training_input_size.height,
    )
    if image_size_wh is not None and image_size_wh != target_dimensions:
        if not network_input.dynamic_spatial_size_supported:
            LOGGER.warning(
                f"Requested image size: {image_size_wh} cannot be applied for model input, as model was trained with "
                f"input resolution and does not support inputs of a different shape. `image_size_wh` gets ignored."
            )
        elif isinstance(network_input.dynamic_spatial_size_mode, DivisiblePadding):
            target_dimensions = (
                make_the_value_divisible(
                    x=image_size_wh[0], by=network_input.dynamic_spatial_size_mode.value
                ),
                make_the_value_divisible(
                    x=image_size_wh[1], by=network_input.dynamic_spatial_size_mode.value
                ),
            )
        elif isinstance(network_input.dynamic_spatial_size_mode, AnySizePadding):
            target_dimensions = image_size_wh
        else:
            raise ModelRuntimeError(
                message=f"Handler for dynamic spatial mode of type {type(network_input.dynamic_spatial_size_mode)} "
                f"is not implemented.",
                help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
            )
    return target_dimensions


def _tensor_size_wh(image: torch.Tensor) -> Tuple[int, int]:
    if image.shape[0] != 3 and image.shape[-1] == 3:
        return image.shape[1], image.shape[0]
    return image.shape[2], image.shape[1]


@torch.inference_mode()
def pre_process_images_tensor(
    images: torch.Tensor,
    image_pre_processing: ImagePreProcessing,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_mode: Optional[ColorMode] = None,
    image_size_wh: Optional[Tuple[int, int]] = None,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    if input_color_mode is None:
        input_color_mode = ColorMode.RGB
    if images.device != target_device:
        images = images.to(target_device)
    if len(images.shape) == 3:
        images = torch.unsqueeze(images, 0)
    if (
        images.shape[1] != network_input.input_channels
        and images.shape[3] == network_input.input_channels
    ):
        images = images.permute(0, 3, 1, 2)
    original_size = ImageDimensions(width=images.shape[3], height=images.shape[2])
    image, static_crop_offset = apply_pre_processing_to_torch_image(
        image=images,
        image_pre_processing=image_pre_processing,
        network_input_channels=network_input.input_channels,
        input_color_mode=input_color_mode,
        pre_processing_overrides=pre_processing_overrides,
        reject_empty_image=network_input.antialias_stretch_shrink,
    )
    target_dimensions = resolve_target_dimensions(
        network_input,
        image_size_wh,
        (image.shape[3], image.shape[2]),
    )
    if network_input.resize_mode not in NUMPY_IMAGES_PREPARATION_HANDLERS:
        raise ModelRuntimeError(
            message=f"Unsupported model input resize mode: {network_input.resize_mode}",
            help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
        )
    return TORCH_IMAGES_PREPARATION_HANDLERS[network_input.resize_mode](
        image,
        network_input,
        input_color_mode,
        original_size,
        ImageDimensions(width=target_dimensions[0], height=target_dimensions[1]),
        static_crop_offset,
    )


def _ensure_image_not_empty(width: int, height: int) -> None:
    if width == 0 or height == 0:
        raise ModelInputError(
            message=f"Cannot resize an empty image: got width {width} and height {height}.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )


def apply_pre_processing_to_torch_image(
    image: torch.Tensor,
    image_pre_processing: ImagePreProcessing,
    network_input_channels: int,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
    *,
    input_color_mode: Optional[ColorMode] = None,
    reject_empty_image: bool = False,
) -> Tuple[torch.Tensor, StaticCropOffset]:
    if input_color_mode is None:
        input_color_mode = ColorMode.RGB
    static_crop_offset = StaticCropOffset(
        offset_x=0,
        offset_y=0,
        crop_width=image.shape[3],
        crop_height=image.shape[2],
    )
    static_crop_overridden = (
        pre_processing_overrides is not None
        and pre_processing_overrides.disable_static_crop
    )
    if (
        image_pre_processing.static_crop
        and image_pre_processing.static_crop.enabled
        and not static_crop_overridden
    ):
        image, static_crop_offset = apply_static_crop_to_torch_image(
            image=image,
            config=image_pre_processing.static_crop,
        )
    if reject_empty_image:
        _ensure_image_not_empty(width=image.shape[3], height=image.shape[2])
    grayscale_overridden = (
        pre_processing_overrides is not None
        and pre_processing_overrides.disable_grayscale
    )
    if (
        image_pre_processing.grayscale
        and image_pre_processing.grayscale.enabled
        and not grayscale_overridden
    ):
        image = apply_grayscale_to_torch_image(
            image=image,
            input_color_mode=input_color_mode,
            num_output_channels=network_input_channels,
        )
    contrast_enhancement_overridden = (
        pre_processing_overrides is not None
        and pre_processing_overrides.disable_contrast_enhancement
    )
    if (
        image_pre_processing.contrast
        and image_pre_processing.contrast.enabled
        and not contrast_enhancement_overridden
    ):
        if (
            image_pre_processing.contrast.type
            not in CONTRAST_ADJUSTMENT_METHODS_FOR_TORCH
        ):
            raise ModelRuntimeError(
                message=f"Unsupported image contrast adjustment type: {image_pre_processing.contrast.type.value}",
                help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
            )
        image = CONTRAST_ADJUSTMENT_METHODS_FOR_TORCH[
            image_pre_processing.contrast.type
        ](image)
    return image, static_crop_offset


def apply_grayscale_to_torch_image(
    image: torch.Tensor,
    input_color_mode: ColorMode,
    num_output_channels: int,
) -> torch.Tensor:
    if image.shape[1] == 1:
        return image

    if input_color_mode is ColorMode.BGR:
        blue, green, red = image[:, 0], image[:, 1], image[:, 2]
    else:
        red, green, blue = image[:, 0], image[:, 1], image[:, 2]
    if image.dtype == torch.uint8:
        gray = (
            red.int() * 9798 + green.int() * 19235 + blue.int() * 3735 + 16384
        ) >> 15
    else:
        gray = red * 0.299 + green * 0.587 + blue * 0.114
    gray = gray.to(dtype=image.dtype).unsqueeze(1)
    gray = gray.expand(-1, num_output_channels, -1, -1)

    return gray


def apply_static_crop_to_torch_image(
    image: torch.Tensor, config: StaticCrop
) -> Tuple[torch.Tensor, StaticCropOffset]:
    width, height = image.shape[3], image.shape[2]
    x_min = int(config.x_min / 100 * width)
    y_min = int(config.y_min / 100 * height)
    x_max = int(config.x_max / 100 * width)
    y_max = int(config.y_max / 100 * height)
    cropped_tensor = image[:, :, y_min:y_max, x_min:x_max]
    offset = StaticCropOffset(
        offset_x=x_min,
        offset_y=y_min,
        crop_width=cropped_tensor.shape[3],
        crop_height=cropped_tensor.shape[2],
    )
    return cropped_tensor, offset


def apply_adaptive_equalization_to_torch_image(image: torch.Tensor) -> torch.Tensor:
    original_device = image.device
    results = []
    for single_image in image:
        single_image_numpy = np.transpose(single_image.cpu().numpy(), (1, 2, 0))
        image = single_image_numpy.astype(np.float32) / 255
        image_adapted = (
            exposure.equalize_adapthist(image, clip_limit=0.03) * 255
        ).astype(np.uint8)
        results.append(torch.from_numpy(image_adapted).to(original_device))
    return torch.stack(results, dim=0).permute(0, 3, 1, 2)


def apply_contrast_stretching_to_torch_image(image: torch.Tensor) -> torch.Tensor:
    original_device = image.device
    results = []
    for single_image in image:
        single_image_numpy = np.transpose(single_image.cpu().numpy(), (1, 2, 0))
        p2 = np.percentile(single_image_numpy, 2)
        p98 = np.percentile(single_image_numpy, 98)
        rescaled_image = exposure.rescale_intensity(
            single_image_numpy, in_range=(p2, p98)
        )
        results.append(torch.from_numpy(rescaled_image).to(original_device))
    return torch.stack(results, dim=0).permute(0, 3, 1, 2)


def apply_histogram_equalization_to_torch_image(image: torch.Tensor) -> torch.Tensor:
    original_device = image.device
    results = []
    for single_image in image:
        single_image_numpy = np.transpose(single_image.cpu().numpy(), (1, 2, 0))
        single_image_numpy = single_image_numpy.astype(np.float32) / 255
        image_equalized = (exposure.equalize_hist(single_image_numpy) * 255).astype(
            np.uint8
        )
        results.append(torch.from_numpy(image_equalized).to(original_device))
    return torch.stack(results, dim=0).permute(0, 3, 1, 2)


CONTRAST_ADJUSTMENT_METHODS_FOR_TORCH = {
    ContrastType.ADAPTIVE_EQUALIZATION: apply_adaptive_equalization_to_torch_image,
    ContrastType.CONTRAST_STRETCHING: apply_contrast_stretching_to_torch_image,
    ContrastType.HISTOGRAM_EQUALIZATION: apply_histogram_equalization_to_torch_image,
}


def _apply_scaling_factor(
    tensor: torch.Tensor, *, scaling_factor: Union[int, float]
) -> torch.Tensor:
    # Integer true division returns torch.get_default_dtype(), which is process-global
    # and can be changed by other threads (transformers' from_pretrained(dtype=...)
    # sets it while loading), so integer inputs are cast to float32 explicitly.
    if not tensor.is_floating_point():
        tensor = tensor.to(dtype=torch.float32)
    scaled_tensor = tensor / scaling_factor

    return scaled_tensor


def _should_antialias(
    network_input: NetworkInputDefinition,
    source_size: ImageDimensions,
    target_size: ImageDimensions,
) -> bool:
    return network_input.antialias_stretch_shrink and (
        target_size.width < source_size.width or target_size.height < source_size.height
    )


def _resize_image_tensor(
    image: torch.Tensor, *, height: int, width: int, antialias: bool = False
) -> torch.Tensor:
    if antialias:
        # PIL returns whole pixel values for uint8 images, so round to match it.
        resized = torch.nn.functional.interpolate(
            image.float(), size=[height, width], mode="bilinear", antialias=True
        )
        return resized.round() if image.dtype == torch.uint8 else resized

    if INFERENCE_MODELS_TENSOR_RESIZE_MATCH_OPENCV and image.dtype == torch.uint8:
        image = resize_uint8_tensor_like_opencv(image, height=height, width=width)
        if image.device.type == "cuda":
            image = image.float()
        return image

    if image.device.type == "cuda":
        image = image.float()
    resized = torch.nn.functional.interpolate(
        image,
        size=[height, width],
        mode="bilinear",
    )
    return resized


def handle_tensor_input_preparation_with_stretch(
    image: torch.Tensor,
    network_input: NetworkInputDefinition,
    input_color_mode: ColorMode,
    original_size: ImageDimensions,
    target_size: ImageDimensions,
    static_crop_offset: StaticCropOffset,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    size_after_pre_processing = ImageDimensions(
        height=image.shape[2], width=image.shape[3]
    )
    image = _resize_image_tensor(
        image,
        height=target_size.height,
        width=target_size.width,
        antialias=_should_antialias(
            network_input, size_after_pre_processing, target_size
        ),
    )
    if input_color_mode != network_input.color_mode:
        image = image[:, [2, 1, 0], :, :]
    if network_input.scaling_factor is not None:
        image = _apply_scaling_factor(
            image, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization is not None:
        if not image.is_floating_point():
            image = image.to(dtype=torch.float32)
        image = functional.normalize(
            image,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    metadata = PreProcessingMetadata(
        pad_left=0,
        pad_top=0,
        pad_right=0,
        pad_bottom=0,
        original_size=original_size,
        size_after_pre_processing=size_after_pre_processing,
        inference_size=target_size,
        scale_width=target_size.width / size_after_pre_processing.width,
        scale_height=target_size.height / size_after_pre_processing.height,
        static_crop_offset=static_crop_offset,
    )
    return image.contiguous(), [metadata] * image.shape[0]


def handle_torch_input_preparation_with_letterbox(
    image: torch.Tensor,
    network_input: NetworkInputDefinition,
    input_color_mode: ColorMode,
    original_size: ImageDimensions,
    target_size: ImageDimensions,
    static_crop_offset: StaticCropOffset,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    original_height, original_width = image.shape[2], image.shape[3]
    size_after_pre_processing = ImageDimensions(
        height=original_height, width=original_width
    )
    scale_w = target_size.width / original_width
    scale_h = target_size.height / original_height
    scale = min(scale_w, scale_h)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)
    pad_top = int((target_size.height - new_height) / 2)
    pad_left = int((target_size.width - new_width) / 2)
    image = _resize_image_tensor(image, height=new_height, width=new_width)
    if input_color_mode != network_input.color_mode:
        image = image[:, [2, 1, 0], :, :]
    final_batch = torch.full(
        (
            image.shape[0],
            image.shape[1],
            target_size.height,
            target_size.width,
        ),
        network_input.padding_value or 0,
        dtype=torch.float32,
        device=image.device,
    )
    final_batch[
        :, :, pad_top : pad_top + new_height, pad_left : pad_left + new_width
    ] = image
    pad_right = target_size.width - pad_left - new_width
    pad_bottom = target_size.height - pad_top - new_height
    metadata = PreProcessingMetadata(
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        original_size=original_size,
        size_after_pre_processing=size_after_pre_processing,
        inference_size=target_size,
        scale_width=scale,
        scale_height=scale,
        static_crop_offset=static_crop_offset,
    )
    if network_input.scaling_factor is not None:
        final_batch = _apply_scaling_factor(
            final_batch, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization is not None:
        if not final_batch.is_floating_point():
            final_batch = final_batch.to(dtype=torch.float32)
        final_batch = functional.normalize(
            final_batch,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    return final_batch.contiguous(), [metadata] * final_batch.shape[0]


def handle_torch_input_preparation_with_center_crop(
    image: torch.Tensor,
    network_input: NetworkInputDefinition,
    input_color_mode: ColorMode,
    original_size: ImageDimensions,
    target_size: ImageDimensions,
    static_crop_offset: StaticCropOffset,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    if input_color_mode != network_input.color_mode:
        image = image[:, [2, 1, 0], :, :]
    size_after_pre_processing = ImageDimensions(
        height=image.shape[2], width=image.shape[3]
    )
    padding_ltrb = [0, 0, 0, 0]
    if (
        target_size.width > size_after_pre_processing.width
        or target_size.height > size_after_pre_processing.height
    ):
        padding_ltrb = [
            (
                (target_size.width - size_after_pre_processing.width) // 2
                if target_size.width > size_after_pre_processing.width
                else 0
            ),
            (
                (target_size.height - size_after_pre_processing.height) // 2
                if target_size.height > size_after_pre_processing.height
                else 0
            ),
            (
                (target_size.width - size_after_pre_processing.width + 1) // 2
                if target_size.width > size_after_pre_processing.width
                else 0
            ),
            (
                (target_size.height - size_after_pre_processing.height + 1) // 2
                if target_size.height > size_after_pre_processing.height
                else 0
            ),
        ]
        image = functional.pad(image, padding_ltrb, fill=0)
    crop_ltrb = [0, 0, 0, 0]
    if target_size.width != image.shape[3] or target_size.height != image.shape[2]:
        crop_top = (image.shape[2] - target_size.height) // 2
        crop_bottom = image.shape[2] - target_size.height - crop_top
        crop_left = (image.shape[3] - target_size.width) // 2
        crop_right = image.shape[3] - target_size.width - crop_left
        crop_ltrb = [crop_left, crop_top, crop_right, crop_bottom]
        image = functional.crop(
            image, crop_top, crop_left, target_size.height, target_size.width
        )
    if target_size.height > size_after_pre_processing.height:
        reported_padding_top = padding_ltrb[1]
        reported_padding_bottom = padding_ltrb[3]
    else:
        reported_padding_top = -crop_ltrb[1]
        reported_padding_bottom = -crop_ltrb[3]
    if target_size.width > size_after_pre_processing.width:
        reported_padding_left = padding_ltrb[0]
        reported_padding_right = padding_ltrb[2]
    else:
        reported_padding_left = -crop_ltrb[0]
        reported_padding_right = -crop_ltrb[2]
    image_metadata = PreProcessingMetadata(
        pad_left=reported_padding_left,
        pad_top=reported_padding_top,
        pad_right=reported_padding_right,
        pad_bottom=reported_padding_bottom,
        original_size=original_size,
        size_after_pre_processing=size_after_pre_processing,
        inference_size=target_size,
        scale_width=1.0,
        scale_height=1.0,
        static_crop_offset=static_crop_offset,
    )
    if network_input.scaling_factor is not None:
        image = _apply_scaling_factor(
            image, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization is not None:
        if not image.is_floating_point():
            image = image.to(dtype=torch.float32)
        image = functional.normalize(
            image,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    return image.contiguous(), [image_metadata] * image.shape[0]


def handle_torch_input_preparation_fitting_longer_edge(
    image: torch.Tensor,
    network_input: NetworkInputDefinition,
    input_color_mode: ColorMode,
    original_size: ImageDimensions,
    target_size: ImageDimensions,
    static_crop_offset: StaticCropOffset,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    original_height, original_width = image.shape[2], image.shape[3]
    size_after_pre_processing = ImageDimensions(
        height=original_height, width=original_width
    )
    scale_ox = target_size.width / size_after_pre_processing.width
    scale_oy = target_size.height / size_after_pre_processing.height
    if scale_ox < scale_oy:
        actual_target_width = target_size.width
        actual_target_height = round(scale_ox * size_after_pre_processing.height)
    else:
        actual_target_width = round(scale_oy * size_after_pre_processing.width)
        actual_target_height = target_size.height
    actual_target_size = ImageDimensions(
        height=actual_target_height,
        width=actual_target_width,
    )
    image = _resize_image_tensor(
        image, height=actual_target_size.height, width=actual_target_size.width
    )
    if input_color_mode != network_input.color_mode:
        image = image[:, [2, 1, 0], :, :]
    image_metadata = PreProcessingMetadata(
        pad_left=0,
        pad_top=0,
        pad_right=0,
        pad_bottom=0,
        original_size=original_size,
        size_after_pre_processing=size_after_pre_processing,
        inference_size=actual_target_size,
        scale_width=actual_target_size.width / size_after_pre_processing.width,
        scale_height=actual_target_size.height / size_after_pre_processing.height,
        static_crop_offset=static_crop_offset,
    )
    if network_input.scaling_factor is not None:
        image = _apply_scaling_factor(
            image, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization is not None:
        if not image.is_floating_point():
            image = image.to(dtype=torch.float32)
        image = functional.normalize(
            image,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    return image.contiguous(), [image_metadata] * image.shape[0]


TORCH_IMAGES_PREPARATION_HANDLERS = {
    ResizeMode.STRETCH_TO: handle_tensor_input_preparation_with_stretch,
    ResizeMode.LETTERBOX: handle_torch_input_preparation_with_letterbox,
    ResizeMode.CENTER_CROP: handle_torch_input_preparation_with_center_crop,
    ResizeMode.FIT_LONGER_EDGE: handle_torch_input_preparation_fitting_longer_edge,
    ResizeMode.LETTERBOX_REFLECT_EDGES: handle_torch_input_preparation_with_letterbox,
}


@torch.inference_mode()
def pre_process_images_tensor_list(
    images: List[torch.Tensor],
    image_pre_processing: ImagePreProcessing,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_mode: Optional[ColorMode] = None,
    image_size_wh: Optional[Tuple[int, int]] = None,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    if network_input.resize_mode not in TORCH_LIST_IMAGES_PREPARATION_HANDLERS:
        raise ModelRuntimeError(
            message=f"Unsupported model input resize mode: {network_input.resize_mode}",
            help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
        )
    if input_color_mode is None:
        input_color_mode = ColorMode.RGB
    target_dimensions = resolve_target_dimensions(
        network_input, image_size_wh, _tensor_size_wh(images[0])
    )
    images, static_crop_offsets, original_sizes = (
        apply_pre_processing_to_list_of_torch_image(
            images=images,
            image_pre_processing=image_pre_processing,
            network_input_channels=network_input.input_channels,
            target_device=target_device,
            input_color_mode=input_color_mode,
            pre_processing_overrides=pre_processing_overrides,
            reject_empty_image=network_input.antialias_stretch_shrink,
        )
    )
    return TORCH_LIST_IMAGES_PREPARATION_HANDLERS[network_input.resize_mode](
        images,
        network_input,
        input_color_mode,
        original_sizes,
        ImageDimensions(width=target_dimensions[0], height=target_dimensions[1]),
        static_crop_offsets,
        target_device,
    )


def apply_pre_processing_to_list_of_torch_image(
    images: List[torch.Tensor],
    image_pre_processing: ImagePreProcessing,
    network_input_channels: int,
    target_device: torch.device,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
    *,
    input_color_mode: Optional[ColorMode] = None,
    reject_empty_image: bool = False,
) -> Tuple[List[torch.Tensor], List[StaticCropOffset], List[ImageDimensions]]:
    result_images, result_offsets, original_sizes = [], [], []
    for image in images:
        if len(image.shape) != 3:
            raise ModelInputError(
                message="When providing List[torch.Tensor] as input, model requires tensors to have 3 dimensions.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )
        image = image.to(target_device)
        if image.shape[0] != 3 and image.shape[-1] == 3:
            image = image.permute(2, 0, 1)
        original_sizes.append(
            ImageDimensions(height=image.shape[1], width=image.shape[2])
        )
        result_image, result_offset = apply_pre_processing_to_torch_image(
            image=image.unsqueeze(0),
            image_pre_processing=image_pre_processing,
            network_input_channels=network_input_channels,
            input_color_mode=input_color_mode,
            pre_processing_overrides=pre_processing_overrides,
            reject_empty_image=reject_empty_image,
        )
        result_images.append(result_image)
        result_offsets.append(result_offset)
    return result_images, result_offsets, original_sizes


def handle_tensor_list_input_preparation_with_stretch(
    images: List[torch.Tensor],
    network_input: NetworkInputDefinition,
    input_color_mode: ColorMode,
    original_sizes: List[ImageDimensions],
    target_size: ImageDimensions,
    static_crop_offsets: List[StaticCropOffset],
    target_device: torch.device,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    processed = []
    images_metadata = []
    for img, offset, original_size in zip(images, static_crop_offsets, original_sizes):
        size_after_pre_processing = ImageDimensions(
            height=img.shape[2], width=img.shape[3]
        )
        if input_color_mode != network_input.color_mode:
            img = img[:, [2, 1, 0], :, :]
        img = _resize_image_tensor(
            img,
            height=target_size.height,
            width=target_size.width,
            antialias=_should_antialias(
                network_input, size_after_pre_processing, target_size
            ),
        )
        if network_input.scaling_factor is not None:
            img = _apply_scaling_factor(
                img, scaling_factor=network_input.scaling_factor
            )
        if network_input.normalization is not None:
            if not img.is_floating_point():
                img = img.to(dtype=torch.float32)
            img = functional.normalize(
                img,
                mean=network_input.normalization[0],
                std=network_input.normalization[1],
            )
        processed.append(img.contiguous())
        image_metadata = PreProcessingMetadata(
            pad_left=0,
            pad_top=0,
            pad_right=0,
            pad_bottom=0,
            original_size=original_size,
            size_after_pre_processing=size_after_pre_processing,
            inference_size=target_size,
            scale_width=target_size.width / size_after_pre_processing.width,
            scale_height=target_size.height / size_after_pre_processing.height,
            static_crop_offset=offset,
        )
        images_metadata.append(image_metadata)
    return torch.concat(processed, dim=0).contiguous(), images_metadata


def handle_tensor_list_input_preparation_with_letterbox(
    images: List[torch.Tensor],
    network_input: NetworkInputDefinition,
    input_color_mode: ColorMode,
    original_sizes: List[ImageDimensions],
    target_size: ImageDimensions,
    static_crop_offsets: List[StaticCropOffset],
    target_device: torch.device,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    num_images = len(images)
    final_batch = torch.full(
        (num_images, 3, target_size.height, target_size.width),
        network_input.padding_value or 0,
        dtype=torch.float32,
        device=target_device,
    )
    images_metadata = []
    for i in range(num_images):
        img = images[i]
        if len(img.shape) != 4:
            raise ModelInputError(
                message="When providing List[torch.Tensor] as input, model requires tensors to have 3 dimensions.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )
        original_size = original_sizes[i]
        size_after_pre_processing = ImageDimensions(
            height=img.shape[2], width=img.shape[3]
        )
        if input_color_mode != network_input.color_mode:
            img = img[:, [2, 1, 0], :, :]
        scale = min(
            target_size.width / size_after_pre_processing.width,
            target_size.height / size_after_pre_processing.height,
        )
        new_w_i = int(size_after_pre_processing.width * scale)
        new_h_i = int(size_after_pre_processing.height * scale)
        pad_top_i = int((target_size.height - new_h_i) / 2)
        pad_left_i = int((target_size.width - new_w_i) / 2)
        img = _resize_image_tensor(img, height=new_h_i, width=new_w_i)
        final_batch[
            i, :, pad_top_i : pad_top_i + new_h_i, pad_left_i : pad_left_i + new_w_i
        ] = img
        pad_right = target_size.width - pad_left_i - new_w_i
        pad_bottom = target_size.height - pad_top_i - new_h_i
        image_metadata = PreProcessingMetadata(
            pad_left=pad_left_i,
            pad_top=pad_top_i,
            pad_right=pad_right,
            pad_bottom=pad_bottom,
            original_size=original_size,
            size_after_pre_processing=size_after_pre_processing,
            inference_size=target_size,
            scale_width=scale,
            scale_height=scale,
            static_crop_offset=static_crop_offsets[i],
        )
        images_metadata.append(image_metadata)
    if network_input.scaling_factor is not None:
        final_batch = _apply_scaling_factor(
            final_batch, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization:
        if not final_batch.is_floating_point():
            final_batch = final_batch.to(dtype=torch.float32)
        final_batch = functional.normalize(
            final_batch,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    return final_batch.contiguous(), images_metadata


def handle_tensor_list_input_preparation_with_center_crop(
    images: List[torch.Tensor],
    network_input: NetworkInputDefinition,
    input_color_mode: ColorMode,
    original_sizes: List[ImageDimensions],
    target_size: ImageDimensions,
    static_crop_offsets: List[StaticCropOffset],
    target_device: torch.device,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    result_tensors, result_metadata = [], []
    for image, offset, original_size in zip(
        images, static_crop_offsets, original_sizes
    ):
        if len(image.shape) != 4:
            raise ModelInputError(
                message="When providing List[torch.Tensor] as input, model requires tensors to have 3 dimensions.",
                help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
            )
        image = image.to(target_device)
        if (
            image.shape[1] != network_input.input_channels
            and image.shape[3] == network_input.input_channels
        ):
            image = image.permute(0, 3, 1, 2)
        tensor, metadata = handle_torch_input_preparation_with_center_crop(
            image=image,
            network_input=network_input,
            input_color_mode=input_color_mode,
            original_size=original_size,
            target_size=target_size,
            static_crop_offset=offset,
        )
        result_tensors.append(tensor)
        result_metadata.append(metadata[0])
    return torch.concat(result_tensors, dim=0), result_metadata


TORCH_LIST_IMAGES_PREPARATION_HANDLERS = {
    ResizeMode.STRETCH_TO: handle_tensor_list_input_preparation_with_stretch,
    ResizeMode.LETTERBOX: handle_tensor_list_input_preparation_with_letterbox,
    ResizeMode.CENTER_CROP: handle_tensor_list_input_preparation_with_center_crop,
    ResizeMode.LETTERBOX_REFLECT_EDGES: handle_tensor_list_input_preparation_with_letterbox,
}


def pre_process_numpy_images_list(
    images: List[np.ndarray],
    image_pre_processing: ImagePreProcessing,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_mode: Optional[ColorMode] = None,
    image_size_wh: Optional[Tuple[int, int]] = None,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    result_tensors, result_metadata = [], []
    for image in images:
        tensor, metadata = pre_process_numpy_image(
            image=image,
            image_pre_processing=image_pre_processing,
            network_input=network_input,
            target_device=target_device,
            input_color_mode=input_color_mode,
            image_size_wh=image_size_wh,
            pre_processing_overrides=pre_processing_overrides,
        )
        result_tensors.append(tensor)
        result_metadata.extend(metadata)
    return torch.concat(result_tensors, dim=0).contiguous(), result_metadata


@torch.inference_mode()
def pre_process_numpy_image(
    image: np.ndarray,
    image_pre_processing: ImagePreProcessing,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_mode: Optional[ColorMode] = None,
    image_size_wh: Optional[Tuple[int, int]] = None,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    if input_color_mode is None:
        input_color_mode = ColorMode.BGR
    original_size = ImageDimensions(width=image.shape[1], height=image.shape[0])
    image, static_crop_offset = apply_pre_processing_to_numpy_image(
        image=image,
        image_pre_processing=image_pre_processing,
        network_input_channels=network_input.input_channels,
        input_color_mode=input_color_mode,
        pre_processing_overrides=pre_processing_overrides,
        reject_empty_image=network_input.antialias_stretch_shrink,
    )
    target_dimensions = resolve_target_dimensions(
        network_input,
        image_size_wh,
        (image.shape[1], image.shape[0]),
    )
    if network_input.resize_mode not in NUMPY_IMAGES_PREPARATION_HANDLERS:
        raise ModelRuntimeError(
            message=f"Unsupported model input resize mode: {network_input.resize_mode}",
            help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
        )
    return NUMPY_IMAGES_PREPARATION_HANDLERS[network_input.resize_mode](
        image,
        network_input,
        target_device,
        input_color_mode,
        original_size,
        ImageDimensions(width=target_dimensions[0], height=target_dimensions[1]),
        static_crop_offset,
    )


def apply_pre_processing_to_numpy_image(
    image: np.ndarray,
    image_pre_processing: ImagePreProcessing,
    network_input_channels: int,
    input_color_mode: Optional[ColorMode] = None,
    pre_processing_overrides: Optional[PreProcessingOverrides] = None,
    reject_empty_image: bool = False,
) -> Tuple[np.ndarray, StaticCropOffset]:
    if input_color_mode is None:
        input_color_mode = ColorMode.BGR
    static_crop_offset = StaticCropOffset(
        offset_x=0,
        offset_y=0,
        crop_width=image.shape[1],
        crop_height=image.shape[0],
    )
    static_crop_overridden = (
        pre_processing_overrides is not None
        and pre_processing_overrides.disable_static_crop
    )
    if (
        image_pre_processing.static_crop
        and image_pre_processing.static_crop.enabled
        and not static_crop_overridden
    ):
        image, static_crop_offset = apply_static_crop_to_numpy_image(
            image=image,
            config=image_pre_processing.static_crop,
        )
    if reject_empty_image:
        _ensure_image_not_empty(width=image.shape[1], height=image.shape[0])
    grayscale_overridden = (
        pre_processing_overrides is not None
        and pre_processing_overrides.disable_grayscale
    )
    if (
        image_pre_processing.grayscale
        and image_pre_processing.grayscale.enabled
        and not grayscale_overridden
    ):
        mode = (
            cv2.COLOR_BGR2GRAY
            if input_color_mode is ColorMode.BGR
            else cv2.COLOR_RGB2GRAY
        )
        image = cv2.cvtColor(image, mode)
        image = np.stack([image] * network_input_channels, axis=2)
    contrast_enhancement_overridden = (
        pre_processing_overrides is not None
        and pre_processing_overrides.disable_contrast_enhancement
    )
    if (
        image_pre_processing.contrast
        and image_pre_processing.contrast.enabled
        and not contrast_enhancement_overridden
    ):
        if (
            image_pre_processing.contrast.type
            not in CONTRAST_ADJUSTMENT_METHODS_FOR_NUMPY
        ):
            raise ModelRuntimeError(
                message=f"Unsupported image contrast adjustment type: {image_pre_processing.contrast.type.value}",
                help_url="https://inference-models.roboflow.com/errors/models-runtime/#modelruntimeerror",
            )
        image = CONTRAST_ADJUSTMENT_METHODS_FOR_NUMPY[
            image_pre_processing.contrast.type
        ](image)
    return image, static_crop_offset


def apply_static_crop_to_numpy_image(
    image: np.ndarray, config: StaticCrop
) -> Tuple[np.ndarray, StaticCropOffset]:
    width, height = image.shape[1], image.shape[0]
    x_min = int(config.x_min / 100 * width)
    y_min = int(config.y_min / 100 * height)
    x_max = int(config.x_max / 100 * width)
    y_max = int(config.y_max / 100 * height)
    result_image = image[y_min:y_max, x_min:x_max]
    return result_image, StaticCropOffset(
        offset_x=x_min,
        offset_y=y_min,
        crop_width=result_image.shape[1],
        crop_height=result_image.shape[0],
    )


def apply_adaptive_equalization_to_numpy_image(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32) / 255
    image_adapted = exposure.equalize_adapthist(image, clip_limit=0.03) * 255
    return image_adapted.astype(np.uint8)


def apply_contrast_stretching_to_numpy_image(image: np.ndarray) -> np.ndarray:
    p2 = np.percentile(image, 2)
    p98 = np.percentile(image, 98)
    return exposure.rescale_intensity(image, in_range=(p2, p98))


def apply_histogram_equalization_to_numpy_image(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32) / 255
    image_equalized = exposure.equalize_hist(image) * 255
    return image_equalized.astype(np.uint8)


CONTRAST_ADJUSTMENT_METHODS_FOR_NUMPY = {
    ContrastType.ADAPTIVE_EQUALIZATION: apply_adaptive_equalization_to_numpy_image,
    ContrastType.CONTRAST_STRETCHING: apply_contrast_stretching_to_numpy_image,
    ContrastType.HISTOGRAM_EQUALIZATION: apply_histogram_equalization_to_numpy_image,
}


def handle_numpy_input_preparation_with_stretch(
    image: np.ndarray,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_mode: ColorMode,
    original_size: ImageDimensions,
    target_size: ImageDimensions,
    static_crop_offset: StaticCropOffset,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    size_after_pre_processing = ImageDimensions(
        height=image.shape[0], width=image.shape[1]
    )
    if _should_antialias(network_input, size_after_pre_processing, target_size):
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(device=target_device)
        tensor = _resize_image_tensor(
            tensor.permute(2, 0, 1).unsqueeze(0),
            height=target_size.height,
            width=target_size.width,
            antialias=True,
        )
    else:
        resized_image = cv2.resize(image, (target_size.width, target_size.height))
        tensor = torch.from_numpy(resized_image).to(device=target_device)
        tensor = torch.unsqueeze(tensor, 0)
        tensor = tensor.permute(0, 3, 1, 2)
    if input_color_mode != network_input.color_mode:
        tensor = tensor[:, [2, 1, 0], :, :]
    if network_input.scaling_factor is not None:
        tensor = _apply_scaling_factor(
            tensor, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization:
        if not tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float32)
        tensor = functional.normalize(
            tensor,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    image_metadata = PreProcessingMetadata(
        pad_left=0,
        pad_top=0,
        pad_right=0,
        pad_bottom=0,
        original_size=original_size,
        size_after_pre_processing=size_after_pre_processing,
        inference_size=target_size,
        scale_width=target_size.width / size_after_pre_processing.width,
        scale_height=target_size.height / size_after_pre_processing.height,
        static_crop_offset=static_crop_offset,
    )
    return tensor.contiguous(), [image_metadata]


def handle_numpy_input_preparation_with_letterbox(
    image: np.ndarray,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_mode: ColorMode,
    original_size: ImageDimensions,
    target_size: ImageDimensions,
    static_crop_offset: StaticCropOffset,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    padding_value = network_input.padding_value or 0
    original_height, original_width = image.shape[0], image.shape[1]
    size_after_pre_processing = ImageDimensions(
        height=original_height, width=original_width
    )
    scale_w = target_size.width / original_width
    scale_h = target_size.height / original_height
    scale = min(scale_w, scale_h)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)
    pad_top = int((target_size.height - new_height) / 2)
    pad_left = int((target_size.width - new_width) / 2)
    scaled_image = cv2.resize(image, (new_width, new_height))
    scaled_image_tensor = torch.from_numpy(scaled_image).to(target_device)
    scaled_image_tensor = scaled_image_tensor.permute(2, 0, 1)
    final_batch = torch.full(
        (
            1,
            image.shape[2],
            target_size.height,
            target_size.width,
        ),
        padding_value,
        dtype=torch.float32,
        device=target_device,
    )
    final_batch[
        0, :, pad_top : pad_top + new_height, pad_left : pad_left + new_width
    ] = scaled_image_tensor
    if input_color_mode != network_input.color_mode:
        final_batch = final_batch[:, [2, 1, 0], :, :]
    pad_right = target_size.width - pad_left - new_width
    pad_bottom = target_size.height - pad_top - new_height
    image_metadata = PreProcessingMetadata(
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        original_size=original_size,
        size_after_pre_processing=size_after_pre_processing,
        inference_size=target_size,
        scale_width=scale,
        scale_height=scale,
        static_crop_offset=static_crop_offset,
    )
    if network_input.scaling_factor is not None:
        final_batch = _apply_scaling_factor(
            final_batch, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization is not None:
        if not final_batch.is_floating_point():
            final_batch = final_batch.to(dtype=torch.float32)
        final_batch = functional.normalize(
            final_batch,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    return final_batch.contiguous(), [image_metadata]


def handle_numpy_input_preparation_with_center_crop(
    image: np.ndarray,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_mode: ColorMode,
    original_size: ImageDimensions,
    target_size: ImageDimensions,
    static_crop_offset: StaticCropOffset,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    original_height, original_width = image.shape[0], image.shape[1]
    size_after_pre_processing = ImageDimensions(
        height=original_height, width=original_width
    )
    canvas = np.zeros((target_size.height, target_size.width, 3), dtype=np.uint8)
    canvas_ox_padding = max(target_size.width - image.shape[1], 0)
    canvas_padding_left = canvas_ox_padding // 2
    canvas_padding_right = canvas_ox_padding - canvas_padding_left
    canvas_oy_padding = max(target_size.height - image.shape[0], 0)
    canvas_padding_top = canvas_oy_padding // 2
    canvas_padding_bottom = canvas_oy_padding - canvas_padding_top
    original_image_ox_padding = max(image.shape[1] - target_size.width, 0)
    original_image_padding_left = original_image_ox_padding // 2
    original_image_padding_right = (
        original_image_ox_padding - original_image_padding_left
    )
    original_image_oy_padding = max(image.shape[0] - target_size.height, 0)
    original_image_padding_top = original_image_oy_padding // 2
    original_image_padding_bottom = (
        original_image_oy_padding - original_image_padding_top
    )
    canvas[
        canvas_padding_top : canvas.shape[0] - canvas_padding_bottom,
        canvas_padding_left : canvas.shape[1] - canvas_padding_right,
    ] = image[
        original_image_padding_top : image.shape[0] - original_image_padding_bottom,
        original_image_padding_left : image.shape[1] - original_image_padding_right,
    ]
    if canvas.shape[0] > image.shape[0]:
        reported_padding_top = canvas_padding_top
        reported_padding_bottom = canvas_padding_bottom
    else:
        reported_padding_top = -original_image_padding_top
        reported_padding_bottom = -original_image_padding_bottom
    if canvas.shape[1] > image.shape[1]:
        reported_padding_left = canvas_padding_left
        reported_padding_right = canvas_padding_right
    else:
        reported_padding_left = -original_image_padding_left
        reported_padding_right = -original_image_padding_right
    image_metadata = PreProcessingMetadata(
        pad_left=reported_padding_left,
        pad_top=reported_padding_top,
        pad_right=reported_padding_right,
        pad_bottom=reported_padding_bottom,
        original_size=original_size,
        size_after_pre_processing=size_after_pre_processing,
        inference_size=target_size,
        scale_width=1.0,
        scale_height=1.0,
        static_crop_offset=static_crop_offset,
    )
    tensor = torch.from_numpy(canvas).to(device=target_device)
    tensor = torch.unsqueeze(tensor, 0)
    tensor = tensor.permute(0, 3, 1, 2)
    if input_color_mode != network_input.color_mode:
        tensor = tensor[:, [2, 1, 0], :, :]
    if network_input.scaling_factor is not None:
        tensor = _apply_scaling_factor(
            tensor, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization:
        if not tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float32)
        tensor = functional.normalize(
            tensor,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    return tensor.contiguous(), [image_metadata]


def handle_numpy_input_preparation_fitting_longer_edge(
    image: np.ndarray,
    network_input: NetworkInputDefinition,
    target_device: torch.device,
    input_color_mode: ColorMode,
    original_size: ImageDimensions,
    target_size: ImageDimensions,
    static_crop_offset: StaticCropOffset,
) -> Tuple[torch.Tensor, List[PreProcessingMetadata]]:
    original_height, original_width = image.shape[0], image.shape[1]
    size_after_pre_processing = ImageDimensions(
        height=original_height, width=original_width
    )
    scale_ox = target_size.width / size_after_pre_processing.width
    scale_oy = target_size.height / size_after_pre_processing.height
    if scale_ox < scale_oy:
        actual_target_width = target_size.width
        actual_target_height = round(scale_ox * size_after_pre_processing.height)
    else:
        actual_target_width = round(scale_oy * size_after_pre_processing.width)
        actual_target_height = target_size.height
    actual_target_size = ImageDimensions(
        height=actual_target_height,
        width=actual_target_width,
    )
    scaled_image = cv2.resize(
        image, (actual_target_size.width, actual_target_size.height)
    )
    image_metadata = PreProcessingMetadata(
        pad_left=0,
        pad_top=0,
        pad_right=0,
        pad_bottom=0,
        original_size=original_size,
        size_after_pre_processing=size_after_pre_processing,
        inference_size=actual_target_size,
        scale_width=actual_target_size.width / size_after_pre_processing.width,
        scale_height=actual_target_size.height / size_after_pre_processing.height,
        static_crop_offset=static_crop_offset,
    )
    tensor = torch.from_numpy(scaled_image).to(device=target_device)
    tensor = torch.unsqueeze(tensor, 0)
    tensor = tensor.permute(0, 3, 1, 2)
    if input_color_mode != network_input.color_mode:
        tensor = tensor[:, [2, 1, 0], :, :]
    if network_input.scaling_factor is not None:
        tensor = _apply_scaling_factor(
            tensor, scaling_factor=network_input.scaling_factor
        )
    if network_input.normalization:
        if not tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float32)
        tensor = functional.normalize(
            tensor,
            mean=network_input.normalization[0],
            std=network_input.normalization[1],
        )
    return tensor.contiguous(), [image_metadata]


NUMPY_IMAGES_PREPARATION_HANDLERS = {
    ResizeMode.STRETCH_TO: handle_numpy_input_preparation_with_stretch,
    ResizeMode.LETTERBOX: handle_numpy_input_preparation_with_letterbox,
    ResizeMode.CENTER_CROP: handle_numpy_input_preparation_with_center_crop,
    ResizeMode.FIT_LONGER_EDGE: handle_numpy_input_preparation_fitting_longer_edge,
    ResizeMode.LETTERBOX_REFLECT_EDGES: handle_numpy_input_preparation_with_letterbox,
}


def extract_input_images_dimensions(
    images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
) -> List[ImageDimensions]:
    if isinstance(images, np.ndarray):
        return [ImageDimensions(height=images.shape[0], width=images.shape[1])]
    if isinstance(images, torch.Tensor):
        if len(images.shape) == 3:
            images = torch.unsqueeze(images, dim=0)
        image_dimensions = []
        for image in images:
            image_dimensions.append(
                ImageDimensions(height=image.shape[1], width=image.shape[2])
            )
        return image_dimensions
    if not isinstance(images, list):
        raise ModelInputError(
            message="Pre-processing supports only np.array or torch.Tensor or list of above.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )
    if not len(images):
        raise ModelInputError(
            message="Detected empty input to the model",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )
    if isinstance(images[0], np.ndarray):
        return [ImageDimensions(height=i.shape[0], width=i.shape[1]) for i in images]
    if isinstance(images[0], torch.Tensor):
        image_dimensions = []
        for image in images:
            image_dimensions.append(
                ImageDimensions(height=image.shape[1], width=image.shape[2])
            )
        return image_dimensions
    raise ModelInputError(
        message=f"Detected unknown input batch element: {type(images[0])}",
        help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
    )


def images_to_pillow(
    images: Union[torch.Tensor, List[torch.Tensor], np.ndarray, List[np.ndarray]],
    input_color_format: Optional[ColorFormat] = None,
    model_color_format: ColorFormat = "rgb",
) -> Tuple[List[Image], List[ImageDimensions]]:
    if isinstance(images, np.ndarray):
        input_color_format = input_color_format or "bgr"
        if input_color_format != model_color_format:
            images = images[:, :, ::-1]
        h, w = images.shape[:2]
        return [PIL.Image.fromarray(images)], [ImageDimensions(height=h, width=w)]
    if isinstance(images, torch.Tensor):
        input_color_format = input_color_format or "rgb"
        if len(images.shape) == 3:
            images = torch.unsqueeze(images, dim=0)
        if input_color_format != model_color_format:
            images = images[:, [2, 1, 0], :, :]
        result = []
        dimensions = []
        for image in images:
            np_image = image.permute(1, 2, 0).cpu().numpy()
            result.append(PIL.Image.fromarray(np_image))
            dimensions.append(
                ImageDimensions(height=np_image.shape[0], width=np_image.shape[1])
            )
        return result, dimensions
    if not isinstance(images, list):
        raise ModelInputError(
            message="Pre-processing supports only np.array or torch.Tensor or list of above.",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )
    if not len(images):
        raise ModelInputError(
            message="Detected empty input to the model",
            help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
        )
    if isinstance(images[0], np.ndarray):
        input_color_format = input_color_format or "bgr"
        if input_color_format != model_color_format:
            images = [i[:, :, ::-1] for i in images]
        dimensions = [
            ImageDimensions(height=i.shape[0], width=i.shape[1]) for i in images
        ]
        images = [PIL.Image.fromarray(i) for i in images]
        return images, dimensions
    if isinstance(images[0], torch.Tensor):
        result = []
        dimensions = []
        input_color_format = input_color_format or "rgb"
        for image in images:
            if input_color_format != model_color_format:
                image = image[[2, 1, 0], :, :]
            np_image = image.permute(1, 2, 0).cpu().numpy()
            result.append(PIL.Image.fromarray(np_image))
            dimensions.append(
                ImageDimensions(height=np_image.shape[0], width=np_image.shape[1])
            )
        return result, dimensions
    raise ModelInputError(
        message=f"Detected unknown input batch element: {type(images[0])}",
        help_url="https://inference-models.roboflow.com/errors/input-validation/#modelinputerror",
    )


def make_the_value_divisible(x: int, by: int) -> int:
    return math.ceil(x / by) * by
