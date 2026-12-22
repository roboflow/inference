"""Convert native V2 output values at the existing Workflows API boundary."""

from dataclasses import replace
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import torch
from fastapi import HTTPException
from roboflow_workflows.core_steps.common.serializers import serialise_image
from roboflow_workflows.core_steps.common.serializers_tensor import (
    serialise_native_classification,
    serialise_native_rle_detections,
    serialise_sv_detections,
    serialize_wildcard_kind,
)
from roboflow_workflows.core_steps.common.utils import _dense_masks_to_coco_rle
from roboflow_workflows.core_steps.models.roboflow.keypoint_detection.v3_tensor import (
    _attach_keypoints_to_bboxes_metadata,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    OriginCoordinatesSystem,
    WorkflowImageData,
)
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.row_identity import classification_parent, row_record
from roboflow_workflows.v2.data.secrets import Secret

from inference_models.models.base.classification import (
    ClassificationPrediction,
    MultiLabelClassificationPrediction,
)
from inference_models.models.base.instance_segmentation import InstanceDetections
from inference_models.models.base.keypoints_detection import KeyPoints
from inference_models.models.base.object_detection import Detections
from inference_models.models.base.types import InstancesRLEMasks


def _identifier(ref):
    # A crop may be returned without the detections it came from. Derive the
    # same ID on either branch without retaining an execution-wide lookup.
    return str(uuid5(NAMESPACE_URL, f"{ref.namespace}/{ref.id}"))


def _image(value, *, stream):
    def parent(mapping, image_id):
        height, width = mapping.frame_size_hw
        left, top = mapping.offset_xy
        return ImageParentMetadata(
            parent_id=image_id,
            origin_coordinates=OriginCoordinatesSystem(
                left_top_x=int(left),
                left_top_y=int(top),
                origin_width=width,
                origin_height=height,
            ),
        )

    bgr = value.to_numpy_bgr()
    root = value.root.frame_id
    parent_id = _identifier(value.parent_row) if value.parent_row else value.image_id
    video = value.video_metadata
    if stream and video is not None:
        # Streamvision names set members "source/index". The V1 client
        # expects the same decimal source index as frames_metadata.
        _, sep, index = video.video_identifier.rpartition("/")
        video = video.model_copy(update={"video_identifier": index if sep else "0"})
    image = WorkflowImageData(
        numpy_image=bgr,
        video_metadata=video,
        parent_metadata=parent(value.parent, parent_id),
        workflow_root_ancestor_metadata=parent(value.root, root),
    )
    return image


def _detections(value, *, points=None):
    record = row_record(value)
    metadata = value.image_metadata or {}
    rows = (
        [dict(item or {}) for item in value.bboxes_metadata]
        if value.bboxes_metadata is not None
        else [{} for _ in range(len(value.xyxy))]
    )
    if record is not None:
        for item, ref in zip(rows, record.refs(), strict=True):
            item["detection_id"] = _identifier(ref)

    boxes = replace(value, bboxes_metadata=rows)
    if points is not None:
        if metadata.get("key_points_classes") is None:
            raise HTTPException(500, "Keypoint model output is missing class metadata.")

        _attach_keypoints_to_bboxes_metadata(
            detections=boxes,
            key_points=points,
            key_points_classes=metadata["key_points_classes"],
        )
    if isinstance(boxes, InstanceDetections):
        # BoundingRect returns the V1 polygon kind even for an RLE input.
        if rows and all("rect" in row for row in rows):
            return serialise_sv_detections(boxes)
        if isinstance(boxes.mask, torch.Tensor):
            dense = boxes.mask.detach().cpu().numpy()
            rle = InstancesRLEMasks.from_coco_rle_masks(
                image_size=tuple(dense.shape[-2:]),
                masks=_dense_masks_to_coco_rle(dense),
            )
            boxes = replace(boxes, mask=rle)
        return serialise_native_rle_detections(boxes)

    return serialise_sv_detections(boxes)


def _classification(value):
    single = isinstance(value, ClassificationPrediction)
    metadata = dict(
        ((value.images_metadata or [{}])[0] if single else value.image_metadata) or {}
    )
    ref = classification_parent(value)
    if ref is not None:
        metadata["parent_id"] = _identifier(ref)
    prediction = (
        replace(value, images_metadata=[metadata])
        if single
        else replace(value, image_metadata=metadata)
    )
    result = serialise_native_classification(prediction)
    if metadata.get("resolved_model"):
        result["resolved_model"] = metadata["resolved_model"]
    return result


def _convert(value, *, preview=False, stream=True):
    if isinstance(value, Secret):
        raise HTTPException(422, "Secret outputs are unavailable.")

    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()

    if isinstance(value, np.ndarray):
        return _convert(value.tolist(), preview=preview, stream=stream)

    if isinstance(value, ImageData):
        image = _image(value, stream=stream)
        return image if preview else serialise_image(image)
    if isinstance(value, (Detections, InstanceDetections)):
        return _detections(value)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], KeyPoints):
        if value[1] is None:
            raise HTTPException(422, "Keypoints require bounding boxes on this API.")
        return _detections(value[1], points=value[0])
    if isinstance(
        value, (ClassificationPrediction, MultiLabelClassificationPrediction)
    ):
        return _classification(value)
    if isinstance(value, (list, tuple)):
        return [_convert(item, preview=preview, stream=stream) for item in value]
    if isinstance(value, dict):
        return {
            key: _convert(item, preview=preview, stream=stream)
            for key, item in value.items()
        }

    result = serialize_wildcard_kind(value=value)
    if result is not None and not isinstance(
        result, (int, float, str, bool, list, dict)
    ):
        raise HTTPException(
            422, f"Unsupported workflow output type {type(value).__name__}."
        )
    return result


def serialize_row(row, *, excluded_fields=None, preview=False, stream=True):
    """Materialize only requested outputs using V1 wire conventions.

    Args:
        row: A native result row of a passive or active workflow.
        excluded_fields: Top-level names to skip before accessing pixels or tensors.
        preview: Keep image objects for WebRTC sinks.
        stream: Normalize stream identifiers for the V1 video client.

    Returns:
        A mapping with the existing client-facing field names and values.
    """
    excluded = set(excluded_fields or ())
    result = {
        key: _convert(value, preview=preview, stream=stream)
        for key, value in row.items()
        if key not in excluded
    }
    return result
