"""Oriented rectangles and exact transformed quadrilaterals in pixel coordinates."""

from dataclasses import dataclass, replace
from typing import Any, List, Optional

import torch
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.kinds import Kind

from inference_models.models.base.object_detection import Detections, OrientedDetections


@dataclass
class QuadrilateralDetections:
    """Ordered corners after a transform that may not preserve right angles.

    Corner order and the optional front flag follow OrientedDetections.
    For a true heading the front edge joins vertices 1 and 2.
    """

    xyxyxyxy: torch.Tensor
    class_id: torch.Tensor
    confidence: torch.Tensor
    heading: Optional[torch.Tensor] = None
    image_metadata: Optional[dict] = None
    bboxes_metadata: Optional[List[dict]] = None

    def __len__(self) -> int:
        return self.xyxyxyxy.shape[0]

    @property
    def xyxy(self) -> torch.Tensor:
        """Return enclosing bounds on the original device."""
        points = self.xyxyxyxy
        return torch.cat((points.amin(1), points.amax(1)), dim=1)


ORIENTED_TYPES = (OrientedDetections, QuadrilateralDetections)


def is_oriented(value: Any) -> bool:
    """Return whether the value carries oriented rows."""
    return isinstance(value, ORIENTED_TYPES)


def geometry(value: Any) -> torch.Tensor:
    """Return stored geometry without computing corners."""
    return value.obb if isinstance(value, OrientedDetections) else value.xyxyxyxy


def bounds(value: Any) -> torch.Tensor:
    """Project half extents directly to avoid materializing four corners."""
    if not isinstance(value, OrientedDetections):
        return value.xyxy
    center = value.obb[:, :2]
    width, height, angle = value.obb[:, 2:].unbind(1)
    c, s = angle.cos().abs(), angle.sin().abs()
    extent = torch.stack((width * c + height * s, width * s + height * c), dim=1) * 0.5
    return torch.cat((center - extent, center + extent), dim=1)


def axis_aligned(value: Any) -> Detections:
    """Return an explicit axis-aligned view of the same rows."""
    return Detections(
        xyxy=bounds(value),
        class_id=value.class_id,
        confidence=value.confidence,
        image_metadata=value.image_metadata,
        bboxes_metadata=value.bboxes_metadata,
    )


def with_tracking(value: Any, tracker_id: Any) -> Any:
    """Attach tracker IDs to new row metadata without changing the geometry."""
    rows = value.bboxes_metadata or [{} for _ in range(len(value))]
    return replace(
        value,
        bboxes_metadata=[
            dict(row, tracker_id=tid) for row, tid in zip(rows, tracker_id, strict=True)
        ],
    )


def _validate(value: Any) -> bool:
    from roboflow_workflows.v2.data.predictions import _check_box_fields, _check_tensor

    if not is_oriented(value):
        raise ContractError("Expected OrientedDetections or QuadrilateralDetections")
    tensor = geometry(value)
    shape = (None, 5) if isinstance(value, OrientedDetections) else (None, 4, 2)
    _check_tensor(tensor, name="oriented geometry", shape=shape, dtype="floating")
    _check_box_fields(value, rows=len(value), device=tensor.device)
    if value.heading is not None:
        _check_tensor(
            value.heading,
            name="heading",
            shape=(len(value),),
            dtype="binary",
            device=tensor.device,
        )
        if value.heading.dtype != torch.bool:
            raise ContractError("heading must have bool dtype")
    return True


def _deserialize(value: Any) -> Any:
    from roboflow_workflows.v2.data.payload_codec import decode_native

    payload = value if is_oriented(value) else decode_native(value)
    _validate(payload)
    return payload


def _serialize(value: Any) -> dict:
    from roboflow_workflows.v2.data.payload_codec import encode_native

    _validate(value)
    return encode_native(value)


def _convert(value, options):
    from roboflow_workflows.v2.data.coordinates import convert_prediction_output

    return convert_prediction_output(value, options)


ORIENTED_OBJECT_DETECTION_PREDICTION_KIND = Kind(
    name="oriented_object_detection_prediction",
    description="Oriented rectangles or ordered quadrilaterals with optional front flags.",
    validate=_validate,
    serialize=_serialize,
    deserialize=_deserialize,
    convert_output=_convert,
)


def concatenate_oriented(items, *, image_metadata, bboxes_metadata):
    """Concatenate compatible rows, promoting mixed geometries to ordered corners."""
    if not all(is_oriented(item) for item in items):
        raise ValueError(
            "Convert oriented detections to axis-aligned boxes before mixing kinds"
        )
    directed = items[0].heading is not None
    if any((item.heading is not None) != directed for item in items):
        raise ValueError(
            "Cannot combine detections with known and unknown heading flags"
        )
    fields = dict(
        class_id=torch.cat([p.class_id for p in items]),
        confidence=torch.cat([p.confidence for p in items]),
        heading=torch.cat([p.heading for p in items]) if directed else None,
        image_metadata=image_metadata,
        bboxes_metadata=bboxes_metadata,
    )
    if all(isinstance(item, OrientedDetections) for item in items):
        return OrientedDetections(obb=torch.cat([p.obb for p in items]), **fields)
    return QuadrilateralDetections(
        xyxyxyxy=torch.cat([p.xyxyxyxy for p in items]), **fields
    )
