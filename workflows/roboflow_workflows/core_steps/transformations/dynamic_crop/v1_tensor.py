"""Tensor-native sibling of ``roboflow_core/dynamic_crop@v1``.

Consumes a native detection prediction (``Detections`` / ``InstanceDetections`` /
``Tuple[KeyPoints, Optional[Detections]]``) and produces one crop per detection
plus the same-shaped prediction translated into the crop's coordinate frame:
``xyxy``, masks (cropped to the box), ``KeyPoints.xy`` and the flattened
``keypoints_xy`` / ``polygon`` / OBB metadata entries are all offset by
``(-x_min, -y_min)``. Tensor-backed crops stay on-device via
``WorkflowImageData.create_crop_from_tensor``.
"""

from copy import deepcopy
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union

import numpy as np
import torch
from pydantic import AliasChoices, ConfigDict, Field
from roboflow_workflows.core_steps.common.oriented import _NATIVE_FRAME_KEYS, NATIVE_OBB
from roboflow_workflows.core_steps.common.tensor_native import (
    HOST_MIRROR_KEYS,
    build_native_image_metadata,
    take_prediction_by_indices,
)
from roboflow_workflows.core_steps.transformations.dynamic_crop.v1 import (
    _resolve_video_crop_identifier,
)
from roboflow_workflows.execution_engine.constants import (
    DETECTION_ID_KEY,
    KEYPOINTS_XY_KEY_IN_SV_DETECTIONS,
    POLYGON_KEY_IN_SV_DETECTIONS,
)
from roboflow_workflows.execution_engine.entities.base import (
    Batch,
    OutputDefinition,
    WorkflowImageData,
)
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.execution_engine.entities.types import (
    FLOAT_ZERO_TO_ONE_KIND,
    IMAGE_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    RGB_COLOR_KIND,
    STRING_KIND,
    Selector,
)
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlock,
    WorkflowBlockManifest,
)
from supervision.config import ORIENTED_BOX_COORDINATES

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.keypoints_detection import KeyPoints
from inference_models.models.base.object_detection import Detections
from inference_models.models.base.types import InstancesRLEMasks
from inference_models.models.common.rle_utils import (
    coco_rle_masks_to_numpy_mask,
    torch_mask_to_coco_rle,
)

TensorNativeDetections = Union[Detections, InstanceDetections]
KeyPointPrediction = Tuple[KeyPoints, Optional[Detections]]
TensorNativePrediction = Union[Detections, InstanceDetections, KeyPointPrediction]

LONG_DESCRIPTION = """
Extract cropped image regions from input images based on bounding boxes from detection model predictions, supporting object detection, instance segmentation, and keypoint detection models with optional background removal using segmentation masks for focused region extraction and multi-stage analysis workflows.

## How This Block Works

This block crops rectangular regions from input images using bounding boxes from detection model outputs, producing individual cropped images for each detected object. The block:

1. Receives input images and detection predictions (object detection, instance segmentation, or keypoint detection) containing bounding boxes
2. Validates that predictions contain detection IDs required for crop tracking
3. Extracts each bounding box from the predictions and crops the corresponding rectangular region from the input image
4. For instance segmentation predictions with `mask_opacity > 0`: Applies background removal by overlaying the segmentation mask, replacing background pixels outside the detected instance with the specified `background_color` and blending with the original crop based on mask opacity
5. Creates cropped image objects with metadata tracking the crop's origin (original image, offset coordinates, detection ID)
6. Translates prediction coordinates from the original image space to the cropped region space (adjusts bounding boxes, masks, keypoints, and polygons to be relative to the crop origin)
7. Returns a list of results for each detection, each containing the cropped image and the translated predictions

The block processes each detection's bounding box independently, creating separate crops for each detected object. For instance segmentation predictions, the optional background removal feature uses the segmentation mask to isolate the detected object from background pixels, useful for creating clean object-focused crops. All prediction coordinates (bounding boxes, keypoints, polygons, mask coordinates) are automatically translated to be relative to the cropped region's top-left corner, ensuring downstream blocks can process the crops correctly. The block increases output dimensionality by one (produces a list of crops per input image), enabling batch processing workflows where each crop can be processed independently.

## Common Use Cases

- **Multi-Stage Object Analysis**: Extract individual object crops from full images for detailed analysis (e.g., detect objects in a scene, crop each detected object, then run OCR or classification on individual crops), enabling focused analysis of specific regions without processing entire images
- **Background Removal for Object Focus**: Create clean object crops with background removed using segmentation masks (e.g., detect and segment objects, crop with background removal, create isolated object images for training or analysis), enabling focused object extraction and cleaner downstream processing
- **Region-Based Processing Pipelines**: Extract regions of interest for specialized processing (e.g., detect text regions, crop each text region, run OCR on crops; detect faces, crop each face, run face recognition), enabling efficient processing of specific image regions
- **Keypoint and Annotation Preservation**: Extract object crops while preserving detection annotations (e.g., detect objects with keypoints, crop objects maintaining keypoint coordinates, analyze keypoints in cropped context), enabling focused analysis with full annotation context
- **Batch Region Extraction**: Extract multiple regions from single images for parallel processing (e.g., detect all objects in image, crop each object separately, process crops in parallel for classification or analysis), enabling efficient batch processing of multiple regions
- **Training Data Preparation**: Create cropped object datasets from annotated images (e.g., detect objects with bounding boxes, crop each object individually, export crops for training data collection), enabling automated extraction of training samples from full images

## Connecting to Other Blocks

This block receives images and detection predictions, producing cropped images:

- **After detection blocks** (e.g., Object Detection, Instance Segmentation, Keypoint Detection) to extract individual object regions based on detected bounding boxes, enabling focused analysis of detected objects in isolation
- **Before classification or analysis blocks** that need object-focused inputs (e.g., OCR for text regions, fine-grained classification for cropped objects, detailed feature extraction), enabling specialized processing of individual regions rather than full images
- **In multi-stage detection workflows** where initial detections are used to extract regions for secondary analysis (e.g., detect vehicles, crop each vehicle, detect license plates in crops), enabling hierarchical detection and analysis pipelines
- **Before visualization blocks** that display individual objects (e.g., display cropped objects separately, create galleries of detected objects, show isolated object annotations), enabling focused visualization of extracted regions
- **After detection blocks with instance segmentation** to create clean object crops with background removal, enabling isolated object images for analysis, training, or presentation
- **In keypoint detection workflows** where keypoint coordinates need to be preserved in cropped contexts (e.g., detect people with keypoints, crop each person, analyze pose in cropped images), enabling keypoint analysis in focused image regions
"""


class BlockManifest(WorkflowBlockManifest):
    model_config = ConfigDict(
        json_schema_extra={
            "name": "Dynamic Crop",
            "version": "v1",
            "short_description": "Crop an image using bounding boxes from a detection model.",
            "long_description": LONG_DESCRIPTION,
            "license": "Apache-2.0",
            "block_type": "transformation",
            "ui_manifest": {
                "section": "transformation",
                "icon": "far fa-crop-alt",
                "blockPriority": 0,
                "popular": True,
            },
        }
    )
    type: Literal["roboflow_core/dynamic_crop@v1", "DynamicCrop", "Crop"]
    images: Selector(kind=[IMAGE_KIND]) = Field(
        title="Image to Crop",
        description="Input image(s) to extract cropped regions from. Can be a single image or batch of images. Each image will be processed with corresponding detection predictions to extract bounding box regions. Cropped regions are extracted based on bounding boxes in the predictions. Can also accept previously cropped images from another Dynamic Crop step for nested cropping workflows.",
        examples=["$inputs.image", "$steps.cropping.crops"],
        validation_alias=AliasChoices("images", "image"),
    )
    predictions: Selector(
        kind=[
            TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
            ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
            TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
            TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
        ]
    ) = Field(
        title="Regions of Interest",
        description="Detection model predictions containing bounding boxes that define regions to crop from the images. Supports object detection (bounding boxes), instance segmentation (bounding boxes with segmentation masks), or keypoint detection (bounding boxes with keypoints) predictions. Each bounding box in the predictions defines a rectangular region to extract. Predictions must include detection IDs for crop tracking. Multiple detections per image result in multiple crops per image.",
        examples=["$steps.my_object_detection_model.predictions"],
        validation_alias=AliasChoices("predictions", "detections"),
    )
    mask_opacity: Union[
        Selector(kind=[FLOAT_ZERO_TO_ONE_KIND]),
        float,
    ] = Field(
        default=0.0,
        le=1.0,
        ge=0.0,
        description="Background removal opacity for instance segmentation crops (0.0 to 1.0). Only applies when predictions contain segmentation masks (instance segmentation predictions). Controls how aggressively background pixels outside the detected instance are removed: 0.0 leaves the crop unchanged (no background removal), 1.0 fully replaces background with background_color, values between blend the original crop with the background. Higher values create cleaner object-focused crops. Set to 0.0 to disable background removal. Requires instance segmentation predictions with masks.",
        json_schema_extra={
            "relevant_for": {
                "predictions": {
                    "kind": [TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND.name],
                    "required": True,
                },
            }
        },
    )
    background_color: Union[
        Selector(kind=[STRING_KIND]),
        Selector(kind=[RGB_COLOR_KIND]),
        str,
        Tuple[int, int, int],
    ] = Field(
        default=(0, 0, 0),
        description="Background color to use when removing background from instance segmentation crops. Only applies when mask_opacity > 0 and predictions contain segmentation masks. Background pixels outside the detected instance mask are replaced with this color. Can be specified as: hex string (e.g., '#431112' or '#fff'), RGB string in parentheses (e.g., '(128, 32, 64)'), or RGB tuple (e.g., (18, 17, 67)). Defaults to black (0, 0, 0). Use white (255, 255, 255) or '#ffffff' for white backgrounds, or match your use case's background requirements. Color values are interpreted as RGB and converted to BGR for image processing.",
        examples=["#431112", "$inputs.bg_color", (18, 17, 67)],
        json_schema_extra={
            "relevant_for": {
                "predictions": {
                    "kind": [TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND.name],
                    "required": True,
                },
            }
        },
    )

    @classmethod
    def get_parameters_accepting_batches(cls) -> List[str]:
        return ["images", "predictions"]

    @classmethod
    def get_output_dimensionality_offset(cls) -> int:
        return 1

    @classmethod
    def describe_outputs(cls) -> List[OutputDefinition]:
        return [
            OutputDefinition(name="crops", kind=[IMAGE_KIND]),
            OutputDefinition(
                name="predictions",
                kind=[
                    TENSOR_NATIVE_OBJECT_DETECTION_PREDICTION_KIND,
                    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    TENSOR_NATIVE_KEYPOINT_DETECTION_PREDICTION_KIND,
                ],
            ),
        ]

    @classmethod
    def get_execution_engine_compatibility(cls) -> Optional[str]:
        return ">=1.3.0,<2.0.0"

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.IMAGE_CROP]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return Discovery[RuntimeRestriction](
            items=[], complete=True, unknown_reasons=[]
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class DynamicCropBlockV1(WorkflowBlock):
    include_source = False
    preserve_track_metadata = False

    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        images: Batch[WorkflowImageData],
        predictions: Batch[TensorNativePrediction],
        mask_opacity: float,
        background_color: Union[str, Tuple[int, int, int]],
    ) -> BlockResult:
        return [
            crop_image(
                image=image,
                predictions=detections,
                mask_opacity=mask_opacity,
                background_color=background_color,
                include_source=self.include_source,
                preserve_track_metadata=self.preserve_track_metadata,
            )
            for image, detections in zip(images, predictions)
        ]


def crop_image(
    image: WorkflowImageData,
    predictions: TensorNativePrediction,
    mask_opacity: float,
    background_color: Union[str, Tuple[int, int, int]],
    detection_id_key: str = DETECTION_ID_KEY,
    include_source: bool = False,
    *,
    preserve_track_metadata: bool = False,
) -> List[Dict[str, Any]]:
    """Crop native predictions and translate their geometry into each crop.

    Args:
        image: Source image and its coordinate lineage.
        predictions: Native predictions with a box for each requested crop.
        mask_opacity: Background-removal strength when masks are available.
        background_color: RGB color used for background removal.
        detection_id_key: Per-detection identifier used to identify each crop.
        include_source: Include the source image and original prediction (v2+).
        preserve_track_metadata: Keep the source video clock per track (v3+).

    Returns:
        One result per box, with empty outputs for non-intersecting boxes.

    Raises:
        ValueError: If nonempty detections have no detection identifiers.
    """
    bbox_detections = _bbox_carrier(predictions)
    if bbox_detections is None or len(bbox_detections) == 0:
        return []
    bboxes_metadata = bbox_detections.bboxes_metadata
    if bboxes_metadata is None or any(
        detection_id_key not in (entry or {}) for entry in bboxes_metadata
    ):
        raise ValueError(
            f"Detections object passed to crop step do not fulfill contract - lack of "
            f"{detection_id_key} key in per-detection metadata."
        )
    # Materialise all (n, 4) corner ints to host in one transfer.
    xyxy_int = bbox_detections.xyxy.round().to(torch.int64).detach().to("cpu").numpy()
    # Clamp corners to image bounds: a negative start index would slice from the
    # end, and clamping keeps the (-x_min, -y_min) translation consistent with the
    # actually-cropped region. Crop whichever representation is already
    # materialised (CHW tensor or HWC numpy) to avoid forcing a numpy->device
    # conversion.
    use_tensor = image.is_tensor_materialised()
    if use_tensor:
        image_height = int(image.tensor_image.shape[1])
        image_width = int(image.tensor_image.shape[2])
    else:
        image_height = int(image.numpy_image.shape[0])
        image_width = int(image.numpy_image.shape[1])
    want_overlay = (
        mask_opacity > 0
        and isinstance(bbox_detections, InstanceDetections)
        and bbox_detections.mask is not None
    )
    crops: List[Dict[str, Any]] = []
    for idx in range(len(bbox_detections)):
        x_min, y_min, x_max, y_max = (int(v) for v in xyxy_int[idx])
        x_min = max(0, min(x_min, image_width))
        y_min = max(0, min(y_min, image_height))
        x_max = max(0, min(x_max, image_width))
        y_max = max(0, min(y_max, image_height))
        detection_id = bboxes_metadata[idx][detection_id_key]

        video_crop_identifier = None
        if preserve_track_metadata:
            video_crop_identifier = _resolve_video_crop_identifier(
                bboxes_metadata[idx].get("tracker_id")
            )

        cropped = _crop_region(
            image=image,
            use_tensor=use_tensor,
            bbox_detections=bbox_detections,
            index=idx,
            detection_id=detection_id,
            box=(x_min, y_min, x_max, y_max),
            want_overlay=want_overlay,
            mask_opacity=mask_opacity,
            background_color=background_color,
            video_crop_identifier=video_crop_identifier,
        )
        if cropped is None:
            empty = {"crops": None, "predictions": None}
            if include_source:
                empty.update(source_image=None, source_prediction=None)
            crops.append(empty)
            continue
        selected_detection = take_prediction_by_indices(
            prediction=predictions, indices=[idx]
        )
        translated_prediction = _translate_single_prediction(
            single=selected_detection,
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
        )
        if (bbox_detections.image_metadata or {}).get(NATIVE_OBB):
            translated_prediction.image_metadata.update(
                build_native_image_metadata(
                    cropped,
                    class_names=translated_prediction.image_metadata.get(
                        "class_names", {}
                    ),
                    prediction_type="oriented-object-detection",
                )
            )
            for entry in translated_prediction.bboxes_metadata or []:
                for key in _NATIVE_FRAME_KEYS:
                    if key in translated_prediction.image_metadata:
                        entry[key] = deepcopy(translated_prediction.image_metadata[key])
        crops.append(
            {
                "crops": cropped,
                # preserve all masks, keypoints, and metadata if present
                "predictions": translated_prediction,
            }
        )
        if include_source:
            crops[-1].update(source_image=image, source_prediction=selected_detection)
    return crops


def _crop_region(
    *,
    image: WorkflowImageData,
    use_tensor: bool,
    bbox_detections,
    index: int,
    detection_id: str,
    box: Tuple[int, int, int, int],
    want_overlay: bool,
    mask_opacity: float,
    background_color: Union[str, Tuple[int, int, int]],
    video_crop_identifier: Optional[str] = None,
) -> Optional[WorkflowImageData]:
    """Crop one detection's region from whichever image representation is
    materialised (CHW tensor on-device, else HWC numpy on host — no forced
    numpy->device conversion). Returns None for an empty (out-of-bounds) box."""
    x_min, y_min, x_max, y_max = box
    preserve_video_metadata = video_crop_identifier is not None
    if use_tensor:
        cropped_tensor_image = image.tensor_image[:, y_min:y_max, x_min:x_max]
        if cropped_tensor_image.numel() == 0:
            return None
        cropped_tensor_image = cropped_tensor_image.contiguous()
        if want_overlay:
            cropped_tensor_image = _overlay_tensor_crop_with_mask(
                crop=cropped_tensor_image,
                detection_mask_2d=_instance_mask_bool_tensor(
                    detections=bbox_detections,
                    index=index,
                    device=cropped_tensor_image.device,
                )[y_min:y_max, x_min:x_max],
                mask_opacity=mask_opacity,
                background_color=background_color,
            )
        cropped_result = WorkflowImageData.create_crop_from_tensor(
            origin_image_data=image,
            crop_identifier=detection_id,
            cropped_tensor_image=cropped_tensor_image,
            offset_x=x_min,
            offset_y=y_min,
            preserve_video_metadata=preserve_video_metadata,
            video_crop_identifier=video_crop_identifier,
        )
        return cropped_result
    cropped_image = image.numpy_image[y_min:y_max, x_min:x_max]
    if cropped_image.size == 0:
        return None
    if want_overlay:
        cropped_image = _overlay_numpy_crop_with_mask(
            crop=cropped_image,
            detection_mask_2d=_instance_mask_bool_numpy(
                detections=bbox_detections,
                index=index,
            )[y_min:y_max, x_min:x_max],
            mask_opacity=mask_opacity,
            background_color=background_color,
        )
    cropped_result = WorkflowImageData.create_crop(
        origin_image_data=image,
        crop_identifier=detection_id,
        cropped_image=cropped_image,
        offset_x=x_min,
        offset_y=y_min,
        preserve_video_metadata=preserve_video_metadata,
        video_crop_identifier=video_crop_identifier,
    )
    return cropped_result


def _bbox_carrier(
    prediction: TensorNativePrediction,
) -> Optional[TensorNativeDetections]:
    """Return the bounding-box ``Detections`` / ``InstanceDetections`` carrier for any
    supported native input. For the keypoint tuple the bbox component supplies xyxy and
    the per-box ``detection_id`` / metadata."""
    if isinstance(prediction, tuple):
        _, detections = prediction
        return detections
    return prediction


def _translate_single_prediction(
    single: TensorNativePrediction,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
) -> TensorNativePrediction:
    """Translate the selected detection to the crop by adjusting
    every geometry field into the crop's coordinate frame (offset
    ``(-x_min, -y_min)``): xyxy is shifted, dense / RLE masks are cropped to the
    box, and the flattened ``keypoints_xy`` / ``polygon`` / OBB metadata plus the
    ``KeyPoints.xy`` tensor are offset. Returns the same shape as the input."""
    is_tuple = isinstance(single, tuple)
    key_points = None
    if is_tuple:
        key_points, detections = single
    else:
        detections = single
    detections = deepcopy(detections)
    offset = torch.tensor(
        [-x_min, -y_min, -x_min, -y_min],
        dtype=detections.xyxy.dtype,
        device=detections.xyxy.device,
    )
    detections.xyxy = detections.xyxy + offset
    if isinstance(detections, InstanceDetections) and detections.mask is not None:
        detections.mask = _crop_native_mask(
            mask=detections.mask, x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max
        )
    _offset_metadata_geometry(
        bboxes_metadata=detections.bboxes_metadata, x_min=x_min, y_min=y_min
    )
    if not is_tuple:
        return detections
    key_points = deepcopy(key_points)
    if key_points.xy.numel() > 0:
        kp_offset = torch.tensor(
            [-x_min, -y_min], dtype=key_points.xy.dtype, device=key_points.xy.device
        )
        key_points.xy = key_points.xy + kp_offset
    return key_points, detections


def _offset_metadata_geometry(
    bboxes_metadata: Optional[List[dict]],
    x_min: int,
    y_min: int,
) -> None:
    """Translate the flattened geometry entries in per-box metadata —
    ``keypoints_xy``, ``polygon``, and the OBB ``xyxyxyxy`` corners — writing
    values back in their original list/array container so the serialiser keeps
    working. The per-box host mirror is dropped: the caller shifted ``xyxy``
    into the crop frame, so a carried mirror would be stale — consumers fall
    back to tensor reads."""
    if not bboxes_metadata:
        return
    offset_xy = np.array([x_min, y_min])
    for entry in bboxes_metadata:
        if not entry:
            continue
        for key in HOST_MIRROR_KEYS:
            entry.pop(key, None)
        if KEYPOINTS_XY_KEY_IN_SV_DETECTIONS in entry:
            entry[KEYPOINTS_XY_KEY_IN_SV_DETECTIONS] = _subtract_offset(
                entry[KEYPOINTS_XY_KEY_IN_SV_DETECTIONS], offset_xy
            )
        if POLYGON_KEY_IN_SV_DETECTIONS in entry:
            entry[POLYGON_KEY_IN_SV_DETECTIONS] = _subtract_offset(
                entry[POLYGON_KEY_IN_SV_DETECTIONS], offset_xy
            )
        if ORIENTED_BOX_COORDINATES in entry:
            entry[ORIENTED_BOX_COORDINATES] = _subtract_offset(
                entry[ORIENTED_BOX_COORDINATES], offset_xy
            )


def _subtract_offset(
    value: Union[List, np.ndarray], offset_xy: np.ndarray
) -> Union[List, np.ndarray]:
    """Subtract ``offset_xy`` ([x, y]) from a coordinate container, preserving the
    container type (python list vs numpy array) and integer dtypes (integer
    coordinates must not silently become floats)."""
    if value is None:
        return value
    was_list = isinstance(value, list)
    array = np.asarray(value)
    if array.size == 0:
        return value
    is_integer = np.issubdtype(array.dtype, np.integer)
    if is_integer:
        shifted = array.astype(np.int64) - offset_xy.astype(np.int64)
    else:
        shifted = array.astype(float) - offset_xy
    return shifted.tolist() if was_list else shifted


def _crop_native_mask(
    mask: Union[torch.Tensor, InstancesRLEMasks],
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
) -> Union[torch.Tensor, InstancesRLEMasks]:
    """Crop a single-instance native mask to the detection box, keeping the same
    carrier (dense torch -> dense torch; RLE -> RLE)."""
    if isinstance(mask, InstancesRLEMasks):
        numpy_masks = coco_rle_masks_to_numpy_mask(mask)  # (1, H, W)
        cropped = numpy_masks[:, y_min:y_max, x_min:x_max]
        target_height = cropped.shape[1]
        target_width = cropped.shape[2]
        rle_masks = [
            torch_mask_to_coco_rle(torch.as_tensor(single_mask, dtype=torch.bool))[
                "counts"
            ]
            for single_mask in cropped
        ]
        return InstancesRLEMasks(
            image_size=(target_height, target_width), masks=rle_masks
        )
    return mask[:, y_min:y_max, x_min:x_max].contiguous()


def _instance_mask_bool_tensor(
    detections: InstanceDetections,
    index: int,
    device: torch.device,
) -> torch.Tensor:
    """Materialise a single instance's full-image mask as a 2-D bool ``torch.Tensor``
    ``(H, W)`` on ``device`` for the background-removal overlay. A dense torch mask
    stays on-device (no host round trip); RLE is decoded one instance at a time and
    moved to ``device`` (the RLE codec is numpy-only)."""
    mask = detections.mask
    if isinstance(mask, InstancesRLEMasks):
        single = coco_rle_masks_to_numpy_mask(
            InstancesRLEMasks(image_size=mask.image_size, masks=[mask.masks[index]])
        )[0].astype(bool)
        return torch.as_tensor(single, dtype=torch.bool, device=device)
    return mask[index].to(device=device, dtype=torch.bool)


def _instance_mask_bool_numpy(
    detections: InstanceDetections,
    index: int,
) -> np.ndarray:
    """Numpy counterpart of ``_instance_mask_bool_tensor``: a single instance's
    full-image ``(H, W)`` bool mask on the host, for the numpy overlay path."""
    mask = detections.mask
    if isinstance(mask, InstancesRLEMasks):
        return coco_rle_masks_to_numpy_mask(
            InstancesRLEMasks(image_size=mask.image_size, masks=[mask.masks[index]])
        )[0].astype(bool)
    return mask[index].detach().to("cpu").numpy().astype(bool)


def _overlay_tensor_crop_with_mask(
    crop: torch.Tensor,
    detection_mask_2d: torch.Tensor,
    mask_opacity: float,
    background_color: Union[str, Tuple[int, int, int]],
) -> torch.Tensor:
    """Background-removal overlay computed entirely on the crop's device (no
    per-crop host round trip). Inside the instance mask the crop is kept verbatim;
    outside it the pixel is faded toward ``background_color``
    (``mask_opacity * bg + (1 - mask_opacity) * crop``). ``crop`` is CHW RGB
    uint8; ``detection_mask_2d`` is a (H, W) bool tensor already sliced to the
    crop box, both on the same device."""
    device = crop.device
    # convert_color_to_bgr_tuple yields BGR; the crop tensor is RGB, so reverse it.
    bgr_color = convert_color_to_bgr_tuple(color=background_color)
    rgb_color = tuple(bgr_color[::-1])
    bg = torch.tensor(rgb_color, dtype=torch.float32, device=device).reshape(3, 1, 1)
    crop_float = crop.to(dtype=torch.float32)
    faded = mask_opacity * bg + (1.0 - mask_opacity) * crop_float
    mask_3c = detection_mask_2d.to(device=device, dtype=torch.bool).unsqueeze(0)
    overlaid = torch.where(mask_3c, crop_float, faded)
    return overlaid.round().clamp_(0, 255).to(dtype=crop.dtype).contiguous()


def _overlay_numpy_crop_with_mask(
    crop: np.ndarray,
    detection_mask_2d: np.ndarray,
    mask_opacity: float,
    background_color: Union[str, Tuple[int, int, int]],
) -> np.ndarray:
    """Numpy counterpart of ``_overlay_tensor_crop_with_mask``: same blend for
    host crops. ``crop`` is HWC BGR uint8 and ``convert_color_to_bgr_tuple``
    already yields BGR, so the colour is used directly (no channel reversal).
    ``detection_mask_2d`` is a (H, W) bool array already sliced to the crop
    box."""
    bgr_color = np.asarray(
        convert_color_to_bgr_tuple(color=background_color), dtype=np.float32
    )
    crop_float = crop.astype(np.float32)
    faded = mask_opacity * bgr_color + (1.0 - mask_opacity) * crop_float
    mask_3c = np.asarray(detection_mask_2d, dtype=bool)[:, :, None]
    overlaid = np.where(mask_3c, crop_float, faded)
    return np.clip(np.round(overlaid), 0, 255).astype(crop.dtype)


def convert_color_to_bgr_tuple(
    color: Union[str, Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    if isinstance(color, str):
        return convert_string_color_to_bgr_tuple(color=color)
    if isinstance(color, tuple) and len(color) == 3:
        return color[::-1]
    raise ValueError(f"Invalid color format: {color}")


def convert_string_color_to_bgr_tuple(color: str) -> Tuple[int, int, int]:
    if color.startswith("#") and len(color) == 7:
        try:
            return tuple(int(color[i : i + 2], 16) for i in (5, 3, 1))
        except ValueError as e:
            raise ValueError(f"Invalid hex color format: {color}") from e
    if color.startswith("#") and len(color) == 4:
        try:
            return tuple(int(color[i] + color[i], 16) for i in (3, 2, 1))
        except ValueError as e:
            raise ValueError(f"Invalid hex color format: {color}") from e
    if color.startswith("(") and color.endswith(")"):
        try:
            return tuple(map(int, color[1:-1].split(",")))[::-1]
        except ValueError as e:
            raise ValueError(f"Invalid tuple color format: {color}") from e
    raise ValueError(f"Invalid hex color format: {color}")
