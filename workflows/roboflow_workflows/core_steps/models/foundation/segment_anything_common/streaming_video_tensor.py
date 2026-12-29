"""Tensor-native adapters shared by SAM2/SAM3 streaming video blocks."""

import uuid
from typing import Dict, List, Tuple

import numpy as np
import torch
from roboflow_workflows.core_steps.common.tensor_native import (
    build_native_image_metadata,
    split_key_point_prediction,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video import (
    BoxPromptMetadata,
    VideoMaskFormat,
    VideoMaskManifest,
)
from roboflow_workflows.environment import WORKFLOWS_IMAGE_TENSOR_DEVICE
from roboflow_workflows.execution_engine.constants import (
    CLASS_NAME_KEY,
    CLASS_NAMES_KEY,
    DETECTION_ID_KEY,
    TRACKER_ID_KEY,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.tensor_native_types import (
    TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
    TENSOR_NATIVE_RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND,
)

from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.types import InstancesRLEMasks
from inference_models.models.common.rle_utils import torch_mask_to_coco_rle

VIDEO_PREDICTION_TYPES = {
    "polygons": "instance-segmentation",
    "rle": "rle-instance-segmentation",
}


class TensorVideoMaskManifest(VideoMaskManifest):
    """Declare tensor-native carriers for the selected video mask format."""

    polygon_kind = TENSOR_NATIVE_INSTANCE_SEGMENTATION_PREDICTION_KIND
    rle_kind = TENSOR_NATIVE_RLE_INSTANCE_SEGMENTATION_PREDICTION_KIND


def extract_box_prompts_tensor(
    boxes_for_image,
) -> Tuple[List[Tuple[float, float, float, float]], List[BoxPromptMetadata]]:
    """Convert tensor-native detections into prompts and metadata.

    Args:
        boxes_for_image: Detections, a keypoint prediction or None for one frame.

    Returns:
        XYXY prompts and corresponding metadata, in prediction order.

    Raises:
        ValueError: If a keypoint prediction has no bounding boxes.
    """
    if boxes_for_image is None:
        return [], []

    _key_points, detections = split_key_point_prediction(boxes_for_image)
    if len(detections) == 0:
        return [], []

    boxes_xyxy: List[Tuple[float, float, float, float]] = []
    metadata: List[BoxPromptMetadata] = []

    # Read each tensor once to avoid synchronizing CUDA for every box.
    class_names = (detections.image_metadata or {}).get(CLASS_NAMES_KEY) or {}
    class_ids = detections.class_id.reshape(-1).tolist()
    confidences = (
        detections.confidence.reshape(-1).tolist()
        if detections.confidence is not None
        else None
    )

    for index, (x1, y1, x2, y2) in enumerate(detections.xyxy.tolist()):
        class_id = int(class_ids[index])
        boxes_xyxy.append((float(x1), float(y1), float(x2), float(y2)))
        bbox_metadata = (
            detections.bboxes_metadata[index]
            if detections.bboxes_metadata is not None
            and index < len(detections.bboxes_metadata)
            else {}
        )
        parent_id = bbox_metadata.get(DETECTION_ID_KEY)
        class_name = bbox_metadata.get(CLASS_NAME_KEY)
        if class_name is None:
            class_name = class_names.get(class_id, "foreground")

        metadata.append(
            BoxPromptMetadata(
                class_id=class_id,
                class_name=str(class_name),
                confidence=(
                    float(confidences[index]) if confidences is not None else 1.0
                ),
                parent_id=str(parent_id) if parent_id is not None else None,
            )
        )

    return boxes_xyxy, metadata


def masks_to_instance_detections(
    masks: np.ndarray,
    obj_ids: np.ndarray,
    image: WorkflowImageData,
    obj_id_metadata: Dict[int, BoxPromptMetadata],
    threshold: float,
    mask_representation: str,
    fallback_class_id: int = 0,
    fallback_class_name: str = "foreground",
    output_format: VideoMaskFormat = "polygons",
) -> InstanceDetections:
    """Convert tracked masks into tensor-native instance detections.

    Args:
        masks: Binary ``(N, H, W)`` masks, one per tracked object.
        obj_ids: Tracker object ids aligned with ``masks``.
        image: Frame the masks belong to.
        obj_id_metadata: Prompt metadata (class and confidence) by object id.
        threshold: Minimum prompt confidence; lower tracks are dropped.
        mask_representation: ``"rle"`` for compact masks or ``"dense"`` for
            boolean tensors.
        fallback_class_id: Class id for objects without prompt metadata.
        fallback_class_name: Class name for objects without prompt metadata.
        output_format: ``"polygons"`` or ``"rle"``; selects the prediction type
            that the serializer reads.

    Returns:
        Instance detections with empty masks dropped.
    """
    height, width = image._read_shape_without_materialization()
    xyxy: List[List[float]] = []
    confidences: List[float] = []
    class_ids: List[int] = []
    class_names_map: Dict[int, str] = {}
    bboxes_metadata: List[dict] = []
    kept_masks: List[np.ndarray] = []

    for mask, obj_id in zip(masks, obj_ids.tolist()):
        metadata = obj_id_metadata.get(int(obj_id))
        confidence = metadata.confidence if metadata is not None else 1.0
        if confidence < threshold:
            continue
        ys, xs = np.where(mask)
        if xs.size == 0:
            continue
        class_id = int(metadata.class_id) if metadata is not None else fallback_class_id
        class_name = (
            metadata.class_name if metadata is not None else fallback_class_name
        )
        xyxy.append(
            [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        )
        confidences.append(float(confidence))
        class_ids.append(class_id)
        class_names_map[class_id] = class_name
        bboxes_metadata.append(
            {
                DETECTION_ID_KEY: str(uuid.uuid4()),
                CLASS_NAME_KEY: class_name,
                TRACKER_ID_KEY: int(obj_id),
            }
        )
        kept_masks.append(mask.astype(bool))

    detection_count = len(kept_masks)
    if detection_count == 0:
        xyxy_tensor = torch.zeros((0, 4), dtype=torch.float32)
        class_id_tensor = torch.zeros((0,), dtype=torch.int64)
        confidence_tensor = torch.zeros((0,), dtype=torch.float32)
        output_masks = (
            InstancesRLEMasks(image_size=(height, width), masks=[])
            if mask_representation == "rle"
            else torch.zeros((0, height, width), dtype=torch.bool)
        )
    else:
        xyxy_tensor = torch.tensor(xyxy, dtype=torch.float32)
        class_id_tensor = torch.tensor(class_ids, dtype=torch.int64)
        confidence_tensor = torch.tensor(confidences, dtype=torch.float32)
        if mask_representation == "rle":
            rle_masks = [
                torch_mask_to_coco_rle(torch.from_numpy(mask)) for mask in kept_masks
            ]
            output_masks = InstancesRLEMasks.from_coco_rle_masks(
                image_size=(height, width), masks=rle_masks
            )
        else:
            output_masks = torch.from_numpy(np.stack(kept_masks, axis=0))

    detections = InstanceDetections(
        xyxy=xyxy_tensor.to(WORKFLOWS_IMAGE_TENSOR_DEVICE),
        class_id=class_id_tensor.to(WORKFLOWS_IMAGE_TENSOR_DEVICE),
        confidence=confidence_tensor.to(WORKFLOWS_IMAGE_TENSOR_DEVICE),
        mask=(
            output_masks
            if isinstance(output_masks, InstancesRLEMasks)
            else output_masks.to(WORKFLOWS_IMAGE_TENSOR_DEVICE)
        ),
    )
    detections.image_metadata = build_native_image_metadata(
        image=image,
        class_names=class_names_map,
        prediction_type=VIDEO_PREDICTION_TYPES[output_format],
        inference_id=str(uuid.uuid4()),
    )
    detections.bboxes_metadata = bboxes_metadata if detection_count else None
    return detections
