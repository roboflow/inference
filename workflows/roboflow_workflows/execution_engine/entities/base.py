import base64
from copy import copy
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from typing import (
    Any,
    Dict,
    Generic,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    TypeVar,
    Union,
)
from uuid import uuid4

import cv2
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from roboflow_workflows.core_steps.models.roboflow.action_recognition.entities import (
    ActionRecognitionPrediction,
    ActionRecognitionResult,
)
from roboflow_workflows.environment import (
    ENABLE_TENSOR_DATA_REPRESENTATION,
    WORKFLOWS_IMAGE_TENSOR_DEVICE,
)
from roboflow_workflows.execution_engine.entities.types import (
    IMAGE_KIND,
    VIDEO_METADATA_KIND,
    WILDCARD_KIND,
    Kind,
)
from roboflow_workflows.utils.images import (
    attempt_loading_image_from_string,
    encode_image_to_jpeg_bytes,
    ensure_local_image_load_allowed,
    load_image_from_url,
)
from torchvision.io import ImageReadMode, decode_image, read_file
from typing_extensions import Annotated, Literal


class OutputDefinition(BaseModel):
    name: str
    kind: List[Kind] = Field(default_factory=lambda: [WILDCARD_KIND])


class CoordinatesSystem(Enum):
    OWN = "own"
    PARENT = "parent"


class JsonField(BaseModel):
    type: Literal["JsonField"]
    name: str
    selector: str
    coordinates_system: CoordinatesSystem = Field(default=CoordinatesSystem.PARENT)

    def get_type(self) -> str:
        return self.type


class WorkflowInput(BaseModel):
    type: str
    name: str
    kind: List[Union[str, Kind]]
    dimensionality: int

    @classmethod
    def is_batch_oriented(cls) -> bool:
        return False


class WorkflowImage(WorkflowInput):
    type: Literal["WorkflowImage", "InferenceImage"]
    name: str
    kind: List[Union[str, Kind]] = Field(default=[IMAGE_KIND])
    dimensionality: int = Field(default=1, ge=1, le=1)

    @classmethod
    def is_batch_oriented(cls) -> bool:
        return True


class WorkflowVideoMetadata(WorkflowInput):
    type: Literal["WorkflowVideoMetadata"]
    name: str
    kind: List[Union[str, Kind]] = Field(default=[VIDEO_METADATA_KIND])
    dimensionality: int = Field(default=1, ge=1, le=1)

    @classmethod
    def is_batch_oriented(cls) -> bool:
        return True


class WorkflowBatchInput(WorkflowInput):
    type: Literal["WorkflowBatchInput"]
    name: str
    kind: List[Union[str, Kind]] = Field(default_factory=lambda: [WILDCARD_KIND])
    dimensionality: int = Field(default=1)

    @classmethod
    def is_batch_oriented(cls) -> bool:
        return True


class WorkflowParameter(WorkflowInput):
    type: Literal["WorkflowParameter", "InferenceParameter"]
    name: str
    kind: List[Union[str, Kind]] = Field(default_factory=lambda: [WILDCARD_KIND])
    default_value: Optional[Union[float, int, str, bool, list, set, dict]] = Field(
        default=None
    )
    dimensionality: int = Field(default=0, ge=0, le=0)


InputType = Annotated[
    Union[WorkflowImage, WorkflowVideoMetadata, WorkflowParameter, WorkflowBatchInput],
    Field(discriminator="type"),
]

B = TypeVar("B")


class Batch(Generic[B]):

    @classmethod
    def init(
        cls,
        content: List[B],
        indices: List[Tuple[int, ...]],
    ) -> "Batch":
        if len(content) != len(indices):
            raise ValueError(
                "Attempted to initialise Batch object providing batch indices of size differing "
                "from size of the data."
            )

        return cls(content=content, indices=indices)

    def __init__(self, content: List[B], indices: Optional[List[Tuple[int, ...]]]):
        self._content = content
        self._indices = indices

    @property
    def indices(self) -> List[Tuple[int, ...]]:
        return copy(self._indices)

    def __getitem__(
        self,
        index: int,
    ) -> B:
        return self._content[index]

    def __len__(self):
        return len(self._content)

    def __iter__(self) -> Iterator[B]:
        yield from self._content

    def remove_by_indices(self, indices_to_remove: Set[tuple]) -> "Batch":
        filtered_content = [
            (
                element
                if not isinstance(element, Batch)
                else element.remove_by_indices(indices_to_remove=indices_to_remove)
            )
            for index, element in zip(self._indices, self._content)
            if index not in indices_to_remove
        ]
        filtered_indices = [
            index for index in self._indices if index not in indices_to_remove
        ]

        return Batch(content=filtered_content, indices=filtered_indices)

    def iter_with_indices(self) -> Iterator[Tuple[Tuple[int, ...], B]]:
        return zip(self._indices, self._content)

    def broadcast(self, n: int) -> "Batch":
        if n <= 0:
            raise ValueError(
                f"Broadcast to size {n} requested which is an invalid operation."
            )

        num_content = len(self._content)

        if num_content == n:
            return self

        if num_content == 1:
            return Batch(content=self._content * n, indices=self._indices * n)

        raise ValueError(f"Could not broadcast batch of size {num_content} to size {n}")


class VideoMetadata(BaseModel):
    video_identifier: str = Field(
        description="Identifier string for video. To be treated as opaque."
    )
    frame_number: int
    frame_timestamp: datetime = Field(
        description="The timestamp of video frame. When processing video it is suggested that "
        "blocks rely on `fps` and `frame_number`, as real-world time-elapse will not "
        "match time-elapse in video file",
    )
    fps: Optional[float] = Field(
        description="Field represents FPS value (if possible to be retrieved)",
        default=None,
    )
    measured_fps: Optional[float] = Field(
        description="Field represents measured FPS of live stream",
        default=None,
    )
    comes_from_video_file: Optional[bool] = Field(
        description="Field is a flag telling if frame comes from video file or stream - "
        "if not possible to be determined - pass None",
        default=None,
    )
    total_frames: Optional[int] = Field(
        description="Total number of frames in the source video file - only set when "
        "frames come from a video file and the container reports the count (may be "
        "approximate for some formats). `frame_number` counts from 1, so "
        "`frame_number / total_frames` gives playback progress. None for "
        "realtime WebRTC uploads and after a source restart or initial seek.",
        default=None,
    )


class ParentOrigin(BaseModel):
    offset_x: int = Field(
        description="Offset from the left of the parent image in pixels"
    )
    offset_y: int = Field(
        description="Offset from the top of the parent image in pixels"
    )
    width: int = Field(
        description="Width of the parent image in pixels",
        gt=0,
    )
    height: int = Field(
        description="Height of the parent image in pixels",
        gt=0,
    )

    @classmethod
    def from_origin_coordinates_system(
        cls, origin_coordinates_system: "OriginCoordinatesSystem"
    ) -> "ParentOrigin":
        return cls(
            offset_x=origin_coordinates_system.left_top_x,
            offset_y=origin_coordinates_system.left_top_y,
            width=origin_coordinates_system.origin_width,
            height=origin_coordinates_system.origin_height,
        )

    def to_origin_coordinates_system(self) -> "OriginCoordinatesSystem":
        return OriginCoordinatesSystem(
            left_top_x=self.offset_x,
            left_top_y=self.offset_y,
            origin_width=self.width,
            origin_height=self.height,
        )


@dataclass(frozen=True)
class OriginCoordinatesSystem:
    left_top_x: int
    left_top_y: int
    origin_width: int
    origin_height: int


@dataclass(frozen=True)
class ImageParentMetadata:
    parent_id: str
    origin_coordinates: Optional[OriginCoordinatesSystem] = None


def pixel_edges_transform(transform: np.ndarray) -> np.ndarray:
    """Convert a pixel-index homography to the edge coordinates used by boxes.

    Args:
        transform: Matrix mapping pixel centers indexed from zero.

    Returns:
        A homography where the first pixel center is (0.5, 0.5).
    """
    shift = np.eye(3)
    shift[:2, 2] = 0.5
    inverse = np.eye(3)
    inverse[:2, 2] = -0.5
    edge_transform = shift @ transform @ inverse
    return edge_transform


def compose_perspective_transform(
    transform: np.ndarray, *, previous: Optional[Tuple[float, ...]]
) -> Tuple[float, ...]:
    """Combine a new image transform with its existing perspective lineage.

    Args:
        transform: Matrix mapping the current coordinates to the new frame.
        previous: Previous transform, recorded as nine row-major coefficients.

    Returns:
        Immutable coefficients for the composed projective transform.
    """
    if previous is not None:
        transform = transform @ np.asarray(previous).reshape(3, 3)

    coefficients = transform.ravel()
    pivot = coefficients[-1]
    if abs(pivot) < 1e-12:
        pivot = coefficients[np.argmax(np.abs(coefficients))]

    if pivot:
        coefficients = coefficients / pivot

    return tuple(coefficients.tolist())


class WorkflowImageData:
    """Container hosting the image in one of several representations, materialised
    lazily on access.

    Layout contract:
      * ``numpy_image``: HWC uint8 BGR (cv2 native); 2-D ``(H, W)`` for
        single-channel images (grayscale / threshold outputs).
      * ``tensor_image``: CHW uint8 RGB on ``WORKFLOWS_IMAGE_TENSOR_DEVICE``;
        ``(1, H, W)`` for single-channel images. Single-channel data carries no
        BGR/RGB semantics, so it is never channel-reversed in either direction.

    Geometry contract: a block that moves pixels must pass the composed
    perspective_transform to copy_and_replace or explicitly set
    source_projection_unavailable=True. A new canvas can have the same
    dimensions as the original, so shape alone cannot establish alignment.

    Mutation contract: representations may be cached simultaneously (fan-out
    readers alternate between them for free) and are exposed as the raw mutable
    buffers - legacy blocks mutate ``numpy_image`` in place (e.g. visualizations
    with ``copy_image=False``) and the class does not police that. A client
    that mutates a representation in place MUST fetch the buffer via the
    property, mutate it, and then declare the mutation via
    ``declare_numpy_image_mutated()`` / ``declare_tensor_image_mutated()``.
    Declaring makes the mutated representation the SOLE source of truth: the
    derived sibling caches are removed so later readers re-derive from the
    mutated pixels, and the original source (base64 string / file / URL
    reference) is cut off as well - it no longer describes the pixels, so
    serialization must never hand it out. A ``base64_image`` access AFTER the
    declare re-encodes from the mutated pixels - that re-derived value is
    valid and cached again. Undeclared in-place mutation leaves sibling caches
    stale."""

    def __init__(
        self,
        parent_metadata: ImageParentMetadata,
        workflow_root_ancestor_metadata: Optional[ImageParentMetadata] = None,
        image_reference: Optional[str] = None,
        base64_image: Optional[str] = None,
        numpy_image: Optional[np.ndarray] = None,
        video_metadata: Optional[VideoMetadata] = None,
        tensor_image: Optional[torch.Tensor] = None,
        perspective_transform: Optional[Tuple[float, ...]] = None,
        source_projection_unavailable: bool = False,
        projection_root_dimensions: Optional[Tuple[int, int]] = None,
        projected_crop: Optional[OriginCoordinatesSystem] = None,
    ):
        if (
            not base64_image
            and numpy_image is None
            and not image_reference
            and tensor_image is None
        ):
            raise ValueError("Could not initialise empty `WorkflowImageData`.")
        self._parent_metadata = parent_metadata
        self._workflow_root_ancestor_metadata = (
            workflow_root_ancestor_metadata
            if workflow_root_ancestor_metadata
            else self._parent_metadata
        )
        self._image_reference = image_reference
        self._base64_image = base64_image
        self._numpy_image = numpy_image
        self._tensor_image = (
            tensor_image.to(WORKFLOWS_IMAGE_TENSOR_DEVICE)
            if tensor_image is not None
            else None
        )
        self._video_metadata = video_metadata
        self._unprojectable_frame_id = (
            str(uuid4()) if source_projection_unavailable else None
        )
        self._projection_root_dimensions = projection_root_dimensions
        self._projected_crop = projected_crop
        self._perspective_transform = (
            None if source_projection_unavailable else perspective_transform
        )
        # Flipped by declare_*_image_mutated(): once an in-place mutation is
        # declared, the original base64/reference sources no longer describe
        # the pixels and must never be decoded again (see the guard in the
        # image properties).
        self._sources_invalidated_by_mutation = False

    @classmethod
    def copy_and_replace(
        cls, origin_image_data: "WorkflowImageData", **kwargs
    ) -> "WorkflowImageData":
        """
        Creates new instance of `WorkflowImageData` with updated property.

        Properties are passed by kwargs, supported properties are:
        * parent_metadata
        * workflow_root_ancestor_metadata
        * image_reference
        * base64_image
        * numpy_image
        * tensor_image
        * video_metadata
        * perspective_transform
        * projection_root_dimensions
        * source_projection_unavailable

        When more than one from ["numpy_image", "base64_image", "image_reference", "tensor_image"]
        args are given, they MUST be compliant.
        """
        parent_metadata = origin_image_data._parent_metadata
        workflow_root_ancestor_metadata = (
            origin_image_data._workflow_root_ancestor_metadata
        )
        image_reference = origin_image_data._image_reference
        base64_image = origin_image_data._base64_image
        numpy_image = origin_image_data._numpy_image
        tensor_image = origin_image_data._tensor_image
        video_metadata = origin_image_data._video_metadata
        if any(
            k in kwargs
            for k in ["numpy_image", "base64_image", "image_reference", "tensor_image"]
        ):
            numpy_image = kwargs.get("numpy_image")
            base64_image = kwargs.get("base64_image")
            image_reference = kwargs.get("image_reference")
            tensor_image = kwargs.get("tensor_image")
        if "parent_metadata" in kwargs:
            if workflow_root_ancestor_metadata is parent_metadata:
                workflow_root_ancestor_metadata = kwargs["parent_metadata"]
            parent_metadata = kwargs["parent_metadata"]
        if "workflow_root_ancestor_metadata" in kwargs:
            if parent_metadata is workflow_root_ancestor_metadata:
                parent_metadata = kwargs["workflow_root_ancestor_metadata"]
            workflow_root_ancestor_metadata = kwargs["workflow_root_ancestor_metadata"]
        if "video_metadata" in kwargs:
            video_metadata = kwargs["video_metadata"]

        inherit_frame = (
            "perspective_transform" not in kwargs
            and "source_projection_unavailable" not in kwargs
        )
        if inherit_frame:
            shape = None
            if kwargs.get("numpy_image") is not None:
                shape = numpy_image.shape[:2]
            elif kwargs.get("tensor_image") is not None:
                shape = tuple(tensor_image.shape[-2:])

            # Checking the grid must not fetch or decode an unread source.
            origin_shape = None
            if origin_image_data._numpy_image is not None:
                origin_shape = origin_image_data._numpy_image.shape[:2]
            elif origin_image_data._tensor_image is not None:
                origin_shape = tuple(origin_image_data._tensor_image.shape[-2:])

            if shape is not None and origin_shape is not None and shape != origin_shape:
                kwargs["source_projection_unavailable"] = True
                inherit_frame = False

        projection = kwargs.get(
            "perspective_transform", origin_image_data.perspective_transform
        )
        # Reading the lazy root property here would pin ordinary segmentation
        # masks to the pre-resize canvas. Only projected detections need that size.
        dimensions = origin_image_data._projection_root_dimensions
        if "projection_root_dimensions" in kwargs:
            # A replay can supply a mapping without knowing the original size.
            dimensions = kwargs["projection_root_dimensions"]
        elif projection is not None and origin_image_data.perspective_transform is None:
            root = workflow_root_ancestor_metadata.origin_coordinates
            dimensions = (
                (root.origin_height, root.origin_width)
                if root is not None
                else origin_image_data._read_shape_without_materialization()
            )

        result = cls(
            parent_metadata=parent_metadata,
            workflow_root_ancestor_metadata=workflow_root_ancestor_metadata,
            image_reference=image_reference,
            base64_image=base64_image,
            numpy_image=numpy_image,
            tensor_image=tensor_image,
            video_metadata=video_metadata,
            perspective_transform=projection,
            projection_root_dimensions=dimensions,
            projected_crop=(
                origin_image_data._projected_crop
                if "perspective_transform" not in kwargs
                and not kwargs.get("source_projection_unavailable", False)
                else None
            ),
            source_projection_unavailable=kwargs.get(
                "source_projection_unavailable",
                origin_image_data.source_projection_unavailable,
            ),
        )
        if inherit_frame and origin_image_data.source_projection_unavailable:
            result._unprojectable_frame_id = origin_image_data.unprojectable_frame_id

        return result

    @classmethod
    def create_crop(
        cls,
        origin_image_data: "WorkflowImageData",
        crop_identifier: str,
        cropped_image: np.ndarray,
        offset_x: int,
        offset_y: int,
        preserve_video_metadata: bool = False,
        video_crop_identifier: Optional[str] = None,
    ) -> "WorkflowImageData":
        """
        Creates new instance of `WorkflowImageData` being a crop of original image,
        making adjustment to all metadata.

        With `preserve_video_metadata`, the crop keeps the origin's video metadata and
        appends `video_crop_identifier` (or `crop_identifier` when it is not given) to
        `video_identifier`. Pass a `video_crop_identifier` that is the same on every
        frame for crops of a fixed region, so blocks keeping per-video state see one
        video instead of a new one per frame.
        """
        origin_height, origin_width = origin_image_data.get_height_and_width()
        parent_metadata = ImageParentMetadata(
            parent_id=crop_identifier,
            origin_coordinates=OriginCoordinatesSystem(
                left_top_x=offset_x,
                left_top_y=offset_y,
                origin_width=origin_width,
                origin_height=origin_height,
            ),
        )
        workflow_root_ancestor_coordinates = replace(
            origin_image_data.workflow_root_ancestor_metadata.origin_coordinates,
            left_top_x=origin_image_data.workflow_root_ancestor_metadata.origin_coordinates.left_top_x
            + offset_x,
            left_top_y=origin_image_data.workflow_root_ancestor_metadata.origin_coordinates.left_top_y
            + offset_y,
        )
        workflow_root_ancestor_metadata = ImageParentMetadata(
            parent_id=origin_image_data.workflow_root_ancestor_metadata.parent_id,
            origin_coordinates=workflow_root_ancestor_coordinates,
        )
        video_metadata = None
        if preserve_video_metadata and origin_image_data._video_metadata is not None:
            video_metadata = copy(origin_image_data._video_metadata)
            video_metadata.video_identifier = (
                f"{video_metadata.video_identifier} | crop: "
                f"{video_crop_identifier or crop_identifier}"
            )
        return WorkflowImageData(
            parent_metadata=parent_metadata,
            workflow_root_ancestor_metadata=workflow_root_ancestor_metadata,
            numpy_image=cropped_image,
            video_metadata=video_metadata,
            projection_root_dimensions=origin_image_data._projection_root_dimensions,
            projected_crop=origin_image_data._projected_crop_after(offset_x, offset_y),
            perspective_transform=origin_image_data._perspective_transform_after_crop(
                offset_x=offset_x, offset_y=offset_y
            ),
            source_projection_unavailable=origin_image_data.source_projection_unavailable,
        )

    @classmethod
    def create_crop_from_tensor(
        cls,
        origin_image_data: "WorkflowImageData",
        crop_identifier: str,
        cropped_tensor_image: torch.Tensor,
        offset_x: int,
        offset_y: int,
        preserve_video_metadata: bool = False,
        video_crop_identifier: Optional[str] = None,
    ) -> "WorkflowImageData":
        """
        Tensor-native mirror of `create_crop`. Identical metadata math;
        the child carries `tensor_image` instead of `numpy_image`.
        """
        origin_h, origin_w = origin_image_data._read_shape_without_materialization()
        parent_metadata = ImageParentMetadata(
            parent_id=crop_identifier,
            origin_coordinates=OriginCoordinatesSystem(
                left_top_x=offset_x,
                left_top_y=offset_y,
                origin_width=origin_w,
                origin_height=origin_h,
            ),
        )
        workflow_root_ancestor_coordinates = replace(
            origin_image_data.workflow_root_ancestor_metadata.origin_coordinates,
            left_top_x=origin_image_data.workflow_root_ancestor_metadata.origin_coordinates.left_top_x
            + offset_x,
            left_top_y=origin_image_data.workflow_root_ancestor_metadata.origin_coordinates.left_top_y
            + offset_y,
        )
        workflow_root_ancestor_metadata = ImageParentMetadata(
            parent_id=origin_image_data.workflow_root_ancestor_metadata.parent_id,
            origin_coordinates=workflow_root_ancestor_coordinates,
        )
        video_metadata = None
        if preserve_video_metadata and origin_image_data._video_metadata is not None:
            video_metadata = copy(origin_image_data._video_metadata)
            video_metadata.video_identifier = (
                f"{video_metadata.video_identifier} | crop: "
                f"{video_crop_identifier or crop_identifier}"
            )
        return WorkflowImageData(
            parent_metadata=parent_metadata,
            workflow_root_ancestor_metadata=workflow_root_ancestor_metadata,
            tensor_image=cropped_tensor_image,
            video_metadata=video_metadata,
            projection_root_dimensions=origin_image_data._projection_root_dimensions,
            projected_crop=origin_image_data._projected_crop_after(offset_x, offset_y),
            perspective_transform=origin_image_data._perspective_transform_after_crop(
                offset_x=offset_x, offset_y=offset_y
            ),
            source_projection_unavailable=origin_image_data.source_projection_unavailable,
        )

    @property
    def perspective_transform(self) -> Optional[Tuple[float, ...]]:
        """Return the immutable transform for this image's perspective frame."""
        return self._perspective_transform

    @property
    def projection_root_dimensions(self) -> Optional[Tuple[int, int]]:
        """Source height and width before the first projection."""
        return self._projection_root_dimensions

    @property
    def projected_root_metadata(self) -> ImageParentMetadata:
        """A warp starts a new pixel grid even when the source mapping is unavailable."""
        root = self.workflow_root_ancestor_metadata
        if (
            self.perspective_transform is None
            and not self.source_projection_unavailable
        ):
            return root
        coordinates = self._projected_crop
        if coordinates is None:
            height, width = self._read_shape_without_materialization()
            coordinates = OriginCoordinatesSystem(0, 0, width, height)
        return replace(root, origin_coordinates=coordinates)

    def _projected_crop_after(
        self, offset_x: int, offset_y: int
    ) -> Optional[OriginCoordinatesSystem]:
        if (
            self.perspective_transform is None
            and not self.source_projection_unavailable
        ):
            return None
        frame = self.projected_root_metadata.origin_coordinates
        return replace(
            frame,
            left_top_x=frame.left_top_x + offset_x,
            left_top_y=frame.left_top_y + offset_y,
        )

    @property
    def source_projection_unavailable(self) -> bool:
        """Report whether root input pixels can no longer be mapped projectively."""
        return self._unprojectable_frame_id is not None

    @property
    def unprojectable_frame_id(self) -> Optional[str]:
        """Identify this carrier's local frame when source projection is unavailable.

        Returns:
            An ephemeral identity shared by predictions from this carrier, or None.
        """
        return self._unprojectable_frame_id

    def compose_source_transform(
        self, transform: np.ndarray
    ) -> Optional[Tuple[float, ...]]:
        """Compose a known root-to-image mapping with a new image transform.

        Args:
            transform: Pixel-index matrix mapping this image to the new frame.

        Returns:
            Root-to-new-frame coefficients, or None if the mapping is unavailable.
        """
        if self.source_projection_unavailable:
            return None

        transform = pixel_edges_transform(transform)
        previous = self.perspective_transform
        if previous is None:
            root = self._workflow_root_ancestor_metadata.origin_coordinates
            if root is None:
                return compose_perspective_transform(transform, previous=None)

            previous = (
                1.0,
                0.0,
                -root.left_top_x,
                0.0,
                1.0,
                -root.left_top_y,
                0.0,
                0.0,
                1.0,
            )
        return compose_perspective_transform(transform, previous=previous)

    def _perspective_transform_after_crop(
        self, *, offset_x: int, offset_y: int
    ) -> Optional[Tuple[float, ...]]:
        if self.perspective_transform is None:
            return None

        translation = np.array(
            [[1.0, 0.0, -offset_x], [0.0, 1.0, -offset_y], [0.0, 0.0, 1.0]]
        )
        transform = compose_perspective_transform(
            translation, previous=self.perspective_transform
        )
        return transform

    @property
    def parent_metadata(self) -> ImageParentMetadata:
        if self._parent_metadata.origin_coordinates is None:
            h, w = self._read_shape_without_materialization()
            origin_coordinates = OriginCoordinatesSystem(
                left_top_y=0,
                left_top_x=0,
                origin_width=w,
                origin_height=h,
            )
            self._parent_metadata = replace(
                self._parent_metadata, origin_coordinates=origin_coordinates
            )
        return self._parent_metadata

    @property
    def workflow_root_ancestor_metadata(self) -> ImageParentMetadata:
        if self._workflow_root_ancestor_metadata.origin_coordinates is None:
            h, w = self._read_shape_without_materialization()
            origin_coordinates = OriginCoordinatesSystem(
                left_top_y=0,
                left_top_x=0,
                origin_width=w,
                origin_height=h,
            )
            self._workflow_root_ancestor_metadata = replace(
                self._workflow_root_ancestor_metadata,
                origin_coordinates=origin_coordinates,
            )
        return self._workflow_root_ancestor_metadata

    def get_height_and_width(self) -> Tuple[int, int]:
        """Read the image size without converting between representations.

        Use this instead of ``numpy_image.shape`` when only the size is needed.
        On an image held as a tensor, ``numpy_image`` copies every pixel to host
        memory, and once more to reverse the channels, before it can answer.

        The size is read from the numpy array when one is cached, otherwise from
        the tensor when one is cached. An image that holds only its source (a
        base64 string, a file or a URL) is decoded through ``numpy_image``, as a
        ``numpy_image.shape`` read would do, so switching such a read to this
        method never changes which representation the image ends up holding.
        Tensor-native blocks that read ``tensor_image`` next use
        ``_read_shape_without_materialization()`` instead, which decodes a
        source-only image into the tensor under
        ``ENABLE_TENSOR_DATA_REPRESENTATION``.

        Returns:
            Tuple of ``(height, width)`` in pixels, equal to
            ``numpy_image.shape[:2]``.
        """
        if self._numpy_image is None and self._tensor_image is not None:
            # tensor_image is CHW -> H=shape[1], W=shape[2]
            height = int(self._tensor_image.shape[1])
            width = int(self._tensor_image.shape[2])
            return height, width

        numpy_image = self.numpy_image
        height, width = numpy_image.shape[0], numpy_image.shape[1]

        return height, width

    def _read_shape_without_materialization(self) -> Tuple[int, int]:
        """Returns (height, width). Prefers whichever representation is already
        set, so no numpy<->tensor conversion is ever triggered. When neither is
        materialised yet (a base64/reference-born image), the source is decoded
        into the representation the current mode works with - tensor under
        ENABLE_TENSOR_DATA_REPRESENTATION (every caller of this helper is a
        tensor-mode block that will need the tensor anyway), numpy otherwise -
        so the shape read does not leave behind a representation the run has no
        use for."""
        if self._numpy_image is not None:
            return self._numpy_image.shape[0], self._numpy_image.shape[1]
        if self._tensor_image is not None:
            # tensor_image is CHW -> H=shape[1], W=shape[2]
            return (
                int(self._tensor_image.shape[1]),
                int(self._tensor_image.shape[2]),
            )
        if ENABLE_TENSOR_DATA_REPRESENTATION:
            tensor = self.tensor_image
            return int(tensor.shape[1]), int(tensor.shape[2])
        np_img = self.numpy_image
        return np_img.shape[0], np_img.shape[1]

    @property
    def numpy_image(self) -> np.ndarray:
        # Layout + mutation contract: see the class docstring. In-place mutators
        # of the returned buffer must call declare_numpy_image_mutated().
        if self._numpy_image is not None:
            return self._numpy_image
        if self._tensor_image is not None:
            if int(self._tensor_image.shape[0]) == 1:
                # Single-channel: (1, H, W) -> (H, W), no channel reversal.
                self._numpy_image = (
                    self._tensor_image.detach().squeeze(0).to("cpu").numpy().copy()
                )
            else:
                # CHW RGB -> HWC BGR
                self._numpy_image = _chw_tensor_to_hwc_numpy_with_reversed_channels(
                    self._tensor_image
                )
            return self._numpy_image
        if self._base64_image:
            # Post-mutation this can only be a RE-DERIVED base64 (the declare
            # nulls the original and base64_image re-encodes from the mutated
            # pixels), so decoding it is always valid - the staleness guard
            # only covers the reference branch below.
            self._numpy_image = attempt_loading_image_from_string(self._base64_image)[0]
            return self._numpy_image
        self._ensure_original_sources_usable()
        if self._image_reference.startswith(
            "http://"
        ) or self._image_reference.startswith("https://"):
            self._numpy_image = load_image_from_url(value=self._image_reference)
        else:
            # Local-filesystem access is a host capability: ask before reading.
            # The decoder stays here - cv2.imread applies EXIF orientation and
            # `_decode_source_to_tensor` deliberately mirrors that, so neither
            # decoder may move behind the port.
            ensure_local_image_load_allowed(self._image_reference)
            self._numpy_image = cv2.imread(self._image_reference)
        return self._numpy_image

    @property
    def tensor_image(self) -> torch.Tensor:
        # Layout + mutation contract: see the class docstring. In-place mutators
        # of the returned tensor must call declare_tensor_image_mutated().
        if self._tensor_image is not None:
            return self._tensor_image
        if self._numpy_image is not None:
            bgr_np = self._numpy_image
            if bgr_np.ndim == 2:
                # Single-channel (grayscale / threshold outputs): (H, W) ->
                # (1, H, W), no channel reversal - there is no BGR/RGB
                # semantics to convert. `.copy()` so the tensor owns its buffer:
                # without it a CPU grayscale tensor aliases `self._numpy_image`
                # (the trailing `.to(...)` is a no-op on CPU), breaking mutation
                # isolation between the two representations - the 3-channel branch
                # below already copies.
                chw = torch.from_numpy(np.ascontiguousarray(bgr_np).copy()).unsqueeze(0)
            else:
                # HWC BGR -> HWC RGB -> CHW RGB; contiguous so model ingestion
                # gets a dense buffer.
                chw = torch.from_numpy(bgr_np[:, :, ::-1].copy()).permute(2, 0, 1)
        else:
            # A base64/reference-born image asked for the tensor first: the
            # source decodes DIRECTLY into a CHW RGB tensor - no numpy hop and
            # nothing cached besides the tensor itself.
            chw = self._decode_source_to_tensor()
        self._tensor_image = chw.contiguous().to(WORKFLOWS_IMAGE_TENSOR_DEVICE)
        return self._tensor_image

    def _decode_source_to_tensor(self) -> torch.Tensor:
        """Decode the base64 / file / URL source straight into a CHW RGB uint8
        tensor via ``torchvision.io`` - no numpy intermediate, no cv2. Only
        reached when neither in-memory representation exists (the constructor
        guarantees a source). EXIF handling mirrors the numpy path: cv2.imdecode
        (the base64 route) does not apply EXIF orientation, cv2.imread (local
        files) does. URLs are the one exception: their bytes come through the
        SSRF-guarded numpy loader today, so they keep a single numpy hop until a
        bytes-level guarded fetcher exists."""
        if self._base64_image:
            # Post-mutation this can only be a RE-DERIVED base64 (see the
            # matching note in numpy_image) - always valid to decode.
            payload = torch.frombuffer(
                bytearray(base64.b64decode(self._base64_image)), dtype=torch.uint8
            )
            return decode_image(payload, mode=ImageReadMode.RGB)
        self._ensure_original_sources_usable()
        if self._image_reference.startswith(
            "http://"
        ) or self._image_reference.startswith("https://"):
            hwc_bgr = load_image_from_url(value=self._image_reference)
            return torch.from_numpy(hwc_bgr[:, :, ::-1].copy()).permute(2, 0, 1)
        ensure_local_image_load_allowed(self._image_reference)
        return decode_image(
            read_file(self._image_reference),
            mode=ImageReadMode.RGB,
            apply_exif_orientation=True,
        )

    def _ensure_original_sources_usable(self) -> None:
        """Guard for the properties' reference-decoding fallback: once an
        in-place mutation was declared, the original file/URL reference no
        longer describes the pixels, so loading from it would silently
        resurrect the pre-mutation image. A cached base64 is deliberately NOT
        covered: the declare nulls the original one, so any base64 present
        afterwards was re-derived from the mutated pixels by ``base64_image``
        and is valid. Reaching this with the flag set means every valid
        channel (mutated representation, re-derived base64) is gone - an
        internal-consistency bug worth failing loudly on, with the cause
        named."""
        if self._sources_invalidated_by_mutation:
            raise ValueError(
                "Cannot load this WorkflowImageData from its original source "
                "reference: an in-place mutation was declared "
                "(declare_numpy_image_mutated / declare_tensor_image_mutated), "
                "which invalidated the original source, and neither the mutated "
                "representation nor a re-derived base64 is materialised any "
                "more. This state is induced by the image mutation - the "
                "pre-mutation source must not be decoded as it no longer "
                "describes the image."
            )

    def declare_numpy_image_mutated(self) -> None:
        """A client that mutated the ``numpy_image`` buffer in place declares it
        here: the mutated numpy becomes the SOLE source of truth. Every other
        channel is cut off - the derived siblings (tensor / base64) are removed
        so later readers re-derive from the mutated pixels, and the original
        source reference is removed too, because it no longer describes these
        pixels (serialization such as ``to_inference_format`` must never hand
        out the pre-mutation source). Declaring a mutation of a representation
        that was never materialised is a caller bug and raises."""
        if self._numpy_image is None:
            raise ValueError(
                "declare_numpy_image_mutated() called, but no numpy representation "
                "is materialised - nothing could have been mutated. Access "
                "`numpy_image` before declaring."
            )
        self._tensor_image = None
        self._base64_image = None
        self._image_reference = None
        self._sources_invalidated_by_mutation = True

    def declare_tensor_image_mutated(self) -> None:
        """A client that mutated the ``tensor_image`` in place declares it here:
        the mutated tensor becomes the SOLE source of truth. Every other channel
        is cut off - the derived siblings (numpy / base64) are removed so later
        readers re-derive from the mutated pixels, and the original source
        reference is removed too, because it no longer describes these pixels.
        Declaring a mutation of a representation that was never materialised is
        a caller bug and raises."""
        if self._tensor_image is None:
            raise ValueError(
                "declare_tensor_image_mutated() called, but no tensor representation "
                "is materialised - nothing could have been mutated. Access "
                "`tensor_image` before declaring."
            )
        self._numpy_image = None
        self._base64_image = None
        self._image_reference = None
        self._sources_invalidated_by_mutation = True

    def is_tensor_materialised(self) -> bool:
        """Whether the CHW RGB tensor image already exists on device.

        ``True`` only when a tensor representation is already present (the caller fed
        one in, or something downstream already built it) — reading ``tensor_image`` is
        then free. ``False`` means only the numpy (HWC BGR) representation is available,
        so accessing ``tensor_image`` would trigger an eager numpy->device conversion.

        Blocks use this to pick the representation that is already materialised instead
        of forcing a conversion: ``tensor_image`` (RGB) when ``True``, ``numpy_image``
        (BGR) otherwise. The check itself does no I/O and never materialises anything.
        """
        return self._tensor_image is not None

    @property
    def base64_image(self) -> str:
        if self._base64_image is not None:
            return self._base64_image
        numpy_image = self.numpy_image
        self._base64_image = base64.b64encode(
            encode_image_to_jpeg_bytes(numpy_image, jpeg_quality=95)
        ).decode("ascii")
        return self._base64_image

    def has_video_metadata(self) -> bool:
        """Whether the image carries video metadata supplied by its producer.

        ``video_metadata`` never fails: for an image without metadata (a still image,
        or a step output built without copying the origin's metadata) it synthesises
        a placeholder with ``frame_number=0`` and ``fps=30``. Blocks that derive time
        from video metadata use this check to tell the placeholder from a real frame.
        """
        return self._video_metadata is not None

    @property
    def video_metadata(self) -> VideoMetadata:
        if self._video_metadata is not None:
            return self._video_metadata
        return VideoMetadata(
            video_identifier=self.parent_metadata.parent_id,
            frame_number=0,
            frame_timestamp=datetime.now(),
            fps=30,
            comes_from_video_file=None,
        )

    def to_inference_format(self, numpy_preferred: bool = False) -> Dict[str, Any]:
        if numpy_preferred:
            return {"type": "numpy_object", "value": self.numpy_image}
        if self._image_reference:
            if self._image_reference.startswith(
                "http://"
            ) or self._image_reference.startswith("https://"):
                return {"type": "url", "value": self._image_reference}
            return {"type": "file", "value": self._image_reference}
        if self._base64_image:
            return {"type": "base64", "value": self.base64_image}
        return {"type": "numpy_object", "value": self.numpy_image}


def _chw_tensor_to_hwc_numpy_with_reversed_channels(
    chw_tensor: torch.Tensor,
) -> np.ndarray:
    """Copy a CHW tensor to host memory as an HWC array with the channels reversed.

    This is the CHW RGB -> HWC BGR step behind ``WorkflowImageData.numpy_image``.
    The tensor is copied to host memory as it is, plane after plane, and OpenCV
    then interleaves the planes in reversed order. Letting numpy do that last
    step (``hwc[:, :, ::-1].copy()`` on the permuted array) gives the same bytes
    but walks the image three bytes at a time, which is many times slower.

    Args:
        chw_tensor: Image tensor in ``(C, H, W)`` layout with more than one
            channel, on any device.

    Returns:
        A new C-contiguous, writeable ``(H, W, C)`` array that owns its memory
        and holds the channels of ``chw_tensor`` in reversed order. It never
        shares memory with the tensor, also when the tensor lives on the CPU.
    """
    is_ordinary_image = (
        chw_tensor.dim() == 3
        and chw_tensor.dtype == torch.uint8
        and 2 <= int(chw_tensor.shape[0]) <= 4
        and chw_tensor.numel() > 0
    )
    if not is_ordinary_image:
        # Shapes and types OpenCV may not interleave keep the generic numpy
        # route, so they behave exactly as they always did.
        hwc = chw_tensor.detach().permute(1, 2, 0).to("cpu").numpy()
        reversed_hwc = hwc[:, :, ::-1].copy()

        return reversed_hwc

    # For a CPU tensor this array is a view of the tensor's own memory - it is
    # only read below; `cv2.merge` writes into a new array.
    chw = chw_tensor.detach().to("cpu").numpy()
    # A plane of a strided tensor (a crop or a permuted view) is not contiguous;
    # for an ordinary tensor `np.ascontiguousarray` returns the plane untouched.
    reversed_planes = [
        np.ascontiguousarray(chw[channel_index])
        for channel_index in range(chw.shape[0] - 1, -1, -1)
    ]
    reversed_hwc = cv2.merge(reversed_planes)

    return reversed_hwc
