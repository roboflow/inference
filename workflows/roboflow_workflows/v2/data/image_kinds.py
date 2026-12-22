"""Media kinds owned by the native V2 image catalogue.

The generic V2 engine never inspects payloads. It calls the hooks of these
``Kind`` objects at its boundaries: ``validate`` when a payload enters or leaves
a block, ``deserialize`` for workflow input values and ``serialize`` for
serialized output rows. Plain values (booleans, integers, floats, lists) use
the engine's built-in kinds instead, so that every catalogue shares one kind
object per name.

Image payloads are ``ImageData`` (see ``image_data``). A workflow image input
may be supplied as, in this order:

1. ``ImageData``: used as is.
2. ``torch.Tensor`` ``(channels, height, width)`` ``uint8``, 1 or 3 (RGB)
   channels: wrapped without copying or moving it.
3. NumPy ``uint8`` ``(height, width, 3)`` RGB or ``(height, width)``: copied
   into a CPU tensor.
4. ``{"type": "base64", "value": <PNG or JPEG>, ...}``: decoded on CPU. The
   provenance keys written by ``serialize`` are restored exactly; V1 keys
   (``parent_id``, ``parent_origin``, ``root_parent_id``,
   ``root_parent_origin``, ``video_metadata``) are read as the V1 adapter does.
5. V1 ``WorkflowImageData``: adapted by ``ImageData.from_workflow_image_data``.

Inputs without an identity get a unique ``input-...`` id. Serialization is the
explicit host boundary: pixels are copied to the host and encoded as PNG next
to the provenance::

    {"type": "base64", "value": <PNG>, "image_id": ..., "parent": {...},
     "root": {...}, "composite_sources": [...], "video_metadata": {...},
     "parent_row": {"namespace": ..., "id": ...}}

``composite_sources``, ``video_metadata`` and ``parent_row`` are present only
when set, so images serialized before ``parent_row`` existed restore unchanged.
V1 crop ids never become a ``parent_row``.
"""

import base64
import warnings
import binascii
import uuid
from dataclasses import replace
from typing import Any, Dict, Mapping

import cv2
import numpy as np
import torch
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.image import CompositeSource, FrameMapping, ImageData
from roboflow_workflows.v2.data.kinds import Kind
from roboflow_workflows.v2.data.row_identity import RowRef

SERIALIZED_IMAGE_TYPE = "base64"
V1_IMAGE_KEYS = (
    "parent_id",
    "parent_origin",
    "root_parent_id",
    "root_parent_origin",
    "video_metadata",
)


def _is_image(payload: Any) -> bool:
    return isinstance(payload, ImageData)


def _image_from_value(value: Any) -> ImageData:
    if isinstance(value, ImageData):
        return value
    if isinstance(value, torch.Tensor):
        return ImageData.from_tensor(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 3 and value.shape[2] == 3:
            warnings.warn(
                "Workflows V2 interprets bare NumPy images as RGB. For OpenCV BGR "
                "frames use ImageData.from_numpy_bgr, or pass ImageData.from_numpy_rgb "
                "to make RGB explicit.",
                UserWarning,
                stacklevel=2,
            )
        return ImageData.from_numpy_rgb(value)
    if isinstance(value, Mapping) and value.get("type") == SERIALIZED_IMAGE_TYPE:
        return _image_from_serialized(value)

    # Imported lazily: the V1 entities module is slow to import.
    from roboflow_workflows.execution_engine.entities.base import WorkflowImageData

    if isinstance(value, WorkflowImageData):
        return ImageData.from_workflow_image_data(value)

    raise ContractError(
        "An image input must be ImageData, a (channels, height, width) uint8 "
        "torch.Tensor, an RGB uint8 numpy array, a V1 WorkflowImageData or "
        f"{{'type': '{SERIALIZED_IMAGE_TYPE}', 'value': <base64 image>}}, "
        f"got {type(value).__name__}"
    )


def _image_from_serialized(value: Mapping[str, Any]) -> ImageData:
    decoded = _decode_base64_image(value.get("value", ""))
    if "image_id" in value:
        image = restore_serialized_provenance(decoded, serialized=value)
    elif any(key in value for key in V1_IMAGE_KEYS):
        image = _image_from_v1_serialized(decoded, serialized=value)
    else:
        image = ImageData.from_numpy_bgr(decoded)

    return image


def restore_serialized_provenance(
    decoded: np.ndarray, *, serialized: Mapping[str, Any]
) -> ImageData:
    """Restore a V2 image after decoding pixels through a host image codec.

    Args:
        decoded: BGR or grayscale uint8 pixels from the host.
        serialized: Native V2 image dictionary with image identity and mappings.

    Returns:
        Image data retaining its parent, root, row and optional video metadata.
    """
    video_metadata = None
    if serialized.get("video_metadata") is not None:
        video_metadata = _video_metadata_from_dict(serialized["video_metadata"])

    composite_sources = serialized.get("composite_sources")
    if composite_sources is not None:
        composite_sources = tuple(
            CompositeSource.from_dict(source) for source in composite_sources
        )

    parent_row = None
    if "parent_row" in serialized:
        parent_row = RowRef.from_dict(serialized["parent_row"])

    try:
        image = replace(
            ImageData.from_numpy_bgr(decoded, image_id=serialized["image_id"]),
            parent=FrameMapping.from_dict(serialized["parent"]),
            root=FrameMapping.from_dict(serialized["root"]),
            video_metadata=video_metadata,
            composite_sources=composite_sources,
            parent_row=parent_row,
        )
    except KeyError as error:
        raise ContractError(
            f"Serialized image with 'image_id' lacks the {error} mapping"
        ) from error

    return image


def _image_from_v1_serialized(
    decoded: np.ndarray, *, serialized: Mapping[str, Any]
) -> ImageData:
    # Build the V1 container the V1 deserializer would build, then adapt it,
    # so both V1 routes share one interpretation of V1 metadata.
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        ParentOrigin,
        WorkflowImageData,
    )

    def parent_metadata(id_key: str, origin_key: str) -> Any:
        if serialized.get(id_key) is None:
            return None
        origin = serialized.get(origin_key)
        coordinates = (
            None
            if origin is None
            else ParentOrigin.model_validate(origin).to_origin_coordinates_system()
        )
        metadata = ImageParentMetadata(
            parent_id=serialized[id_key], origin_coordinates=coordinates
        )
        return metadata

    own_metadata = parent_metadata("parent_id", "parent_origin")
    if own_metadata is None:
        own_metadata = ImageParentMetadata(parent_id=f"input-{uuid.uuid4().hex}")

    video_metadata = None
    if serialized.get("video_metadata") is not None:
        video_metadata = _video_metadata_from_dict(serialized["video_metadata"])

    v1_image = WorkflowImageData(
        parent_metadata=own_metadata,
        workflow_root_ancestor_metadata=parent_metadata(
            "root_parent_id", "root_parent_origin"
        ),
        numpy_image=decoded,
        video_metadata=video_metadata,
    )
    image = ImageData.from_workflow_image_data(v1_image)

    return image


def _decode_base64_image(encoded: Any) -> np.ndarray:
    # Returns OpenCV order: (height, width, 3) BGR or (height, width) grayscale.
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, TypeError, ValueError) as error:
        raise ContractError(f"Image input holds invalid base64: {error}") from error

    buffer = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ContractError("Image input base64 does not decode to an image")

    is_gray = decoded.ndim == 2
    is_color = decoded.ndim == 3 and decoded.shape[2] == 3
    if decoded.dtype != np.uint8 or not (is_gray or is_color):
        # Alpha, 16-bit and other layouts: 8-bit color, as before.
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    return decoded


def _video_metadata_from_dict(value: Mapping[str, Any]) -> Any:
    from roboflow_workflows.execution_engine.entities.base import VideoMetadata

    video_metadata = VideoMetadata.model_validate(value)

    return video_metadata


def _image_to_serialized(image: ImageData) -> Dict[str, Any]:
    # Host boundary: the only place image pixels leave their device.
    bgr = image.to_numpy_bgr()
    encoded, png = cv2.imencode(".png", bgr)
    if not encoded:
        raise ContractError(f"Cannot encode image of shape {bgr.shape} as PNG")

    serialized = {
        "type": SERIALIZED_IMAGE_TYPE,
        "value": base64.b64encode(png.tobytes()).decode("ascii"),
        "image_id": image.image_id,
        "parent": image.parent.to_dict(),
        "root": image.root.to_dict(),
    }
    if image.composite_sources is not None:
        serialized["composite_sources"] = [
            source.to_dict() for source in image.composite_sources
        ]
    if image.video_metadata is not None:
        serialized["video_metadata"] = image.video_metadata.model_dump(mode="json")
    if image.parent_row is not None:
        serialized["parent_row"] = image.parent_row.to_dict()

    return serialized


def _is_crop_summary(payload: Any) -> bool:
    if not isinstance(payload, Mapping):
        return False

    counts = [payload.get(key) for key in ("crop_count", "image_height", "image_width")]
    valid = all(
        isinstance(count, int) and not isinstance(count, bool) for count in counts
    )

    return valid


IMAGE_KIND = Kind(
    name="image",
    description=(
        "ImageData: (channels, height, width) uint8 torch tensor, 1 or 3 (RGB) "
        "channels, with image identity and parent/root provenance."
    ),
    validate=_is_image,
    deserialize=_image_from_value,
    serialize=_image_to_serialized,
)
CROP_SUMMARY_KIND = Kind(
    name="crop_summary",
    description=(
        "Mapping describing one cropped image: integer crop_count, image_height "
        "and image_width, plus kept_regions and crop_dimensions lists."
    ),
    validate=_is_crop_summary,
)
