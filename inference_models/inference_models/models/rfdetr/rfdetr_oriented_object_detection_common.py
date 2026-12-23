"""Helper functions for the native RF-DETR OBB backends. Angles are clockwise image-space radians.

No model class lives here. The ONNX and TRT classes call these functions for the package contract (frozen class
heading policy, class mapping, declared resize), the preprocessing that reproduces the training images and the
decoding of ``dets``/``labels``/``heading``.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from inference_models.entities import ImageDimensions
from inference_models.models.base.object_detection import OrientedDetections
from inference_models.models.common.model_packages import get_model_package_contents
from inference_models.models.common.roboflow.model_packages import (
    ColorMode,
    ImagePreProcessing,
    InferenceConfig,
    NetworkInputDefinition,
    ResizeMode,
    align_training_input_size_with_model,
    ensure_input_size_within_limit,
    parse_class_names_file,
    parse_inference_config,
)
from inference_models.models.common.roboflow.pre_processing import (
    apply_pre_processing_to_numpy_image,
)
from inference_models.models.rfdetr.class_remapping import prepare_class_remapping

TRAINING_LETTERBOX_PADDING = 114
OUTPUT_NAMES = ("dets", "labels", "heading")


@dataclass(frozen=True)
class OrientedPreprocessingMetadata:
    """Realized input transform: per-axis scale, then the offset of the image's origin in the model input.

    A letterbox scales and pads (offsets >= 0); a center crop also scales the crop or padding offset
    from version pixels to model pixels.
    """

    original_size: ImageDimensions
    scale_width: float
    scale_height: float
    pad_left: float
    pad_top: float
    inference_size: ImageDimensions
    crop_offset_x: int = 0
    crop_offset_y: int = 0


@dataclass(frozen=True)
class OrientedPackage:
    """A native OBB package's parsed contract, independent of the backend."""

    class_heading: Dict[str, bool]
    class_names: List[str]
    output_indices: List[int]
    inference_config: InferenceConfig
    files: Dict[str, str]


def load_oriented_package(
    model_name_or_path: str,
    weights_files: List[str],
    max_input_resolution=None,
) -> OrientedPackage:
    """Parse the files every native OBB package shares, plus the backend's *weights_files*.

    The class heading policy (which classes have a front) is the package's ``inference_config.json``
    ``oriented_boxes.class_heading``, frozen at training.

    Raises:
        ValueError: Without a class heading policy, or when the package's classes disagree with it.
    """
    files = get_model_package_contents(
        model_package_dir=model_name_or_path,
        elements=["class_names.txt", "inference_config.json", *weights_files],
    )
    class_names = parse_class_names_file(files["class_names.txt"])
    config = parse_inference_config(
        config_path=files["inference_config.json"],
        allowed_resize_modes={ResizeMode.LETTERBOX, ResizeMode.CENTER_CROP},
        max_allowed_input_size=max_input_resolution,
    )
    if config.oriented_boxes is None:
        raise ValueError(
            "Native OBB requires the class heading policy in inference_config.json (oriented_boxes.class_heading)"
        )
    class_heading = dict(config.oriented_boxes.class_heading)
    indices = list(range(len(class_names)))
    if config.class_names_operations:
        class_names, remapping = prepare_class_remapping(
            class_names=class_names,
            class_names_operations=config.class_names_operations,
            device=torch.device("cpu"),
        )
        indices = remapping.remaining_class_ids.tolist()
    if not class_names or any(name not in class_heading for name in class_names):
        raise ValueError(
            "Native OBB class names disagree with frozen class heading policy"
        )
    return OrientedPackage(
        class_heading=class_heading,
        class_names=class_names,
        output_indices=indices,
        inference_config=config,
        files=files,
    )


def check_model_input(
    package: OrientedPackage, resolution: int, max_input_resolution=None
) -> None:
    """Check the declared preprocessing against the model's own square input size.

    Args:
        package: Loaded oriented detection package with its preprocessing settings.
        resolution: Side length of the model input in pixels.
        max_input_resolution: Optional upper bound on the model input size.

    Raises:
        ValueError: When the declared preprocessing is not the training one (RGB, /255, ImageNet normalization, a
            letterbox padding value in [0, 255]) or the Fill crop dimensions are invalid or exceed the pixel limit.
    """
    config = align_training_input_size_with_model(
        package.inference_config,
        model_input_height=resolution,
        model_input_width=resolution,
    )
    ensure_input_size_within_limit(
        inference_config=config, max_allowed_input_size=max_input_resolution
    )
    network = config.network_input
    dims = network.dataset_version_resize_dimensions
    if network.resize_mode == ResizeMode.CENTER_CROP and dims is not None:
        if dims.width <= 0 or dims.height <= 0:
            raise ValueError(
                f"Fill requires positive dimensions, got {dims.width}x{dims.height}"
            )
        if Image.MAX_IMAGE_PIXELS and dims.width * dims.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError(
                f"Fill crop {dims.width}x{dims.height} exceeds the {Image.MAX_IMAGE_PIXELS} pixel limit"
            )
    if (
        network.color_mode != ColorMode.RGB
        or network.input_channels != 3
        or (
            network.resize_mode == ResizeMode.LETTERBOX
            and (
                not isinstance(network.padding_value, int)
                or not 0 <= network.padding_value <= 255
            )
        )
        or network.scaling_factor != 255
        or network.normalization != ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ):
        raise ValueError("Native OBB package preprocessing differs from training")


def check_output_shapes(shapes: Dict[str, Tuple], output_indices: List[int]) -> None:
    """Check ``dets[B,Q,5]``, ``labels[B,Q,C]`` and ``heading[B,Q,4]`` against the class mapping."""
    if set(shapes) != set(OUTPUT_NAMES) or any(len(s) != 3 for s in shapes.values()):
        raise ValueError(
            "Native OBB requires dets[B,Q,5], labels[B,Q,C], heading[B,Q,4]"
        )
    if shapes["dets"][-1] != 5 or shapes["heading"][-1] != 4:
        raise ValueError("Invalid OBB output geometry or heading shape")
    labels = shapes["labels"][-1]
    if not isinstance(labels, int) or labels <= 0 or max(output_indices) >= labels:
        raise ValueError("OBB output class mapping exceeds labels dimension")


def pre_process_images(
    images: Union[torch.Tensor, np.ndarray, List[torch.Tensor], List[np.ndarray]],
    image_pre_processing: ImagePreProcessing,
    network_input: NetworkInputDefinition,
    resolution: int,
    input_color_format: Optional[str] = None,
    pre_processing_overrides=None,
) -> Tuple[np.ndarray, List[OrientedPreprocessingMetadata]]:
    """Apply the package's resize (letterbox or center crop) and ImageNet normalization, as in training.

    ``letterbox`` is the training Letterbox (rounded max-side resize, integer centered padding in *padding_value*).
    ``center-crop`` is the version's Fill (with center crop) in: crop or pad black to the version dimensions
    before letterboxing to the model input. Angles are unchanged by either.

    Args:
        images: uint8 HWC NumPy images (BGR, as cv2 reads them) or CHW tensors (RGB); lists/batches accepted.
        image_pre_processing: The package's static image pre-processing.
        network_input: Package resize mode, version dimensions and padding value.
        resolution: Side of the model's square input.
        input_color_format: "rgb" or "bgr"; overrides the default channel order of the input type.
        pre_processing_overrides: Optional overrides of the static pre-processing.

    Returns:
        Float32 BCHW array and exact per-image inverse transform metadata.
    """
    if isinstance(images, (torch.Tensor, np.ndarray)):
        images = list(images) if images.ndim == 4 else [images]
    if not len(images):
        raise ValueError("Native OBB requires a nonempty image batch")
    arrays, metas = [], []
    for image in images:
        # The library's convention: NumPy images are BGR and tensors RGB unless the caller says otherwise.
        color_format = input_color_format or (
            "rgb" if isinstance(image, torch.Tensor) else "bgr"
        )
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().permute(1, 2, 0).numpy()
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Native OBB requires uint8 three-channel images")
        if color_format == "bgr":
            image = image[:, :, ::-1]
        original_height, original_width = image.shape[:2]
        image, crop = apply_pre_processing_to_numpy_image(
            image=image,
            image_pre_processing=image_pre_processing,
            network_input_channels=3,
            input_color_mode=ColorMode.RGB,
            pre_processing_overrides=pre_processing_overrides,
        )
        source = Image.fromarray(image)
        offset_x = offset_y = 0
        padding_value = network_input.padding_value
        if network_input.resize_mode == ResizeMode.CENTER_CROP:
            # Fill crops the dataset version first. Training then letterboxes that image.
            dims = network_input.dataset_version_resize_dimensions
            width, height = (
                (dims.width, dims.height) if dims else (resolution, resolution)
            )
            # Truncate towards zero so the odd pixel falls on the right or bottom.
            offset_x = int((width - source.width) / 2)
            offset_y = int((height - source.height) / 2)
            source = source.crop(
                (-offset_x, -offset_y, width - offset_x, height - offset_y)
            )
            padding_value = TRAINING_LETTERBOX_PADDING

        w, h = source.size
        scale = resolution / max(h, w)
        resized_width = max(1, round(w * scale))
        resized_height = max(1, round(h * scale))
        left, top = (resolution - resized_width) // 2, (
            resolution - resized_height
        ) // 2
        resized = source.resize(
            (resized_width, resized_height), resample=Image.Resampling.BILINEAR
        )
        canvas = Image.new("RGB", (resolution, resolution), (padding_value,) * 3)
        canvas.paste(resized, (left, top))
        array = np.asarray(canvas).astype(np.float32) / 255.0
        array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        arrays.append(array.transpose(2, 0, 1))
        metas.append(
            OrientedPreprocessingMetadata(
                original_size=ImageDimensions(
                    height=original_height, width=original_width
                ),
                scale_width=resized_width / w,
                scale_height=resized_height / h,
                pad_left=left + offset_x * resized_width / w,
                pad_top=top + offset_y * resized_height / h,
                inference_size=ImageDimensions(height=resolution, width=resolution),
                crop_offset_x=crop.offset_x,
                crop_offset_y=crop.offset_y,
            )
        )
    batch = np.stack(arrays)
    return batch, metas


def post_process_predictions(
    model_results,
    pre_processing_meta: List[OrientedPreprocessingMetadata],
    class_names: List[str],
    class_heading: Dict[str, bool],
    output_indices: List[int],
    resolution: int,
    confidence: Optional[float] = None,
    max_detections: Optional[int] = None,
) -> List[OrientedDetections]:
    """Select class/query rows and invert the input transform (letterbox or center crop) in float.

    Args:
        model_results: Three raw arrays or tensors in dets, labels, heading order.
        pre_processing_meta: Metadata returned by ``pre_process_images``.
        class_names: Class names after the package's class remapping.
        class_heading: Class name -> whether the class has a front.
        output_indices: Columns of ``labels`` that correspond to *class_names*.
        resolution: Side of the model's square input.
        confidence: Minimum sigmoid class confidence (default .5).
        max_detections: Maximum detections per image (default 300).

    Returns:
        Native boxes with class identity and heading flags, one entry per image. ``image_metadata`` holds
        ``class_heading`` (the table passed in), ``image_dimensions`` and the ``native_obb`` marker.

    Raises:
        ValueError: If graph values, row alignment or heading are malformed.
    """
    boxes, logits, headings = (torch.as_tensor(v).detach().cpu() for v in model_results)
    if (
        boxes.ndim != 3
        or boxes.shape[-1] != 5
        or headings.shape != (*boxes.shape[:2], 4)
        or logits.shape[:2] != boxes.shape[:2]
        or len(boxes) != len(pre_processing_meta)
    ):
        raise ValueError("Unaligned native OBB graph outputs")
    if not all(torch.isfinite(v).all() for v in (boxes, logits, headings)):
        raise ValueError(
            "Native OBB geometry/logits must be finite with positive sides"
        )
    threshold = 0.5 if confidence is None else confidence
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("Native OBB confidence must be a number in [0,1]")
    cap = 300 if max_detections is None else max_detections
    if not isinstance(cap, int) or cap < 0:
        raise ValueError("Native OBB max_detections must be a nonnegative integer")
    indices = torch.tensor(output_indices)
    results = []
    for image_boxes, image_logits, image_heading, meta in zip(
        boxes, logits, headings, pre_processing_meta
    ):
        scores = image_logits[:, indices].float().sigmoid()
        # Exported graphs can have zero-filled unused query slots. They cannot
        # describe a rectangle, regardless of the class logits in that slot.
        scores = torch.where((image_boxes[:, 2:4] > 0).all(-1)[:, None], scores, -1.0)
        flat = scores.flatten()
        selected = torch.argsort(flat, descending=True, stable=True)[:cap]
        selected = selected[flat[selected] > threshold]
        query, cls = selected // len(indices), selected % len(indices)
        chosen = image_boxes[query].clone().float()
        sides = image_heading[query].argmax(-1)
        directed = torch.tensor(
            [class_heading[class_names[int(c)]] for c in cls],
            dtype=torch.bool,
        )
        sides = torch.where(directed, sides, 0)
        swap = sides % 2 == 1
        chosen[swap, 2:4] = chosen[swap, 2:4].flip(-1)
        chosen[:, 4] = (chosen[:, 4] + sides * (torch.pi / 2) + torch.pi) % (
            2 * torch.pi
        ) - torch.pi
        chosen[:, :4] *= resolution
        chosen[:, 0] = (
            chosen[:, 0] - meta.pad_left
        ) / meta.scale_width + meta.crop_offset_x
        chosen[:, 1] = (
            chosen[:, 1] - meta.pad_top
        ) / meta.scale_height + meta.crop_offset_y
        # Training scales ordered sides by the mean of the realized resize
        # ratios, while centers use each axis's own ratio.
        chosen[:, 2:4] /= (meta.scale_width + meta.scale_height) / 2
        results.append(
            OrientedDetections(
                image_metadata={
                    "native_obb": True,
                    "class_heading": dict(class_heading),
                    "image_dimensions": [
                        meta.original_size.height,
                        meta.original_size.width,
                    ],
                },
                confidence=flat[selected],
                class_id=cls.to(device="cpu", dtype=torch.int32),
                obb=chosen,
                heading=directed,
            )
        )
    return results
