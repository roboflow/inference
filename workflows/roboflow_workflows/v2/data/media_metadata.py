"""Immutable geometry and clock records. Neither record retains image storage."""

import math
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any

from roboflow_workflows.v2.data.batch import (
    SampleContext,
    TemporalContext,
    TimeCoverage,
    TimeSpan,
    Timestamp,
)
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.image import CompositeSource, FrameMapping, ImageData
from roboflow_workflows.v2.data.kinds import Kind


@dataclass(frozen=True)
class ImageMetadata:
    """Image dimensions and mappings from local pixels into parent and root pixels."""

    image_id: str
    width: int
    height: int
    channels: int
    parent: FrameMapping
    root: FrameMapping
    composite_sources: tuple[CompositeSource, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.image_id, str) or not self.image_id:
            raise ContractError("image_id must be a non-empty string")
        for size in (self.width, self.height, self.channels):
            if type(size) is not int or size < 1:
                raise ContractError("Image dimensions must be positive integers")
        if not all(isinstance(item, FrameMapping) for item in (self.parent, self.root)):
            raise ContractError("Expected parent and root frame mappings")
        if self.composite_sources is not None and not (
            isinstance(self.composite_sources, tuple)
            and all(
                isinstance(item, CompositeSource) for item in self.composite_sources
            )
        ):
            raise ContractError("Expected a tuple of composite sources")

    @classmethod
    def from_image(cls, image: ImageData) -> "ImageMetadata":
        """Read dimensions and immutable mappings without reading pixels."""
        return cls(
            image_id=image.image_id,
            width=image.width,
            height=image.height,
            channels=image.channels,
            parent=image.parent,
            root=image.root,
            composite_sources=image.composite_sources,
        )

    def to_dict(self) -> dict:
        """Serialize local geometry, retaining composite tile mappings."""
        return {
            "image_id": self.image_id,
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "parent": self.parent.to_dict(),
            "root": self.root.to_dict(),
            "composite_sources": (
                None
                if self.composite_sources is None
                else [source.to_dict() for source in self.composite_sources]
            ),
        }

    @classmethod
    def from_dict(cls, value: dict) -> "ImageMetadata":
        """Restore serialized dimensions and mappings."""
        data = dict(value)
        for key in ("parent", "root"):
            data[key] = FrameMapping.from_dict(data[key])
        if data.get("composite_sources") is not None:
            data["composite_sources"] = tuple(
                CompositeSource.from_dict(item) for item in data["composite_sources"]
            )

        return cls(**data)


def _encode_time(value: TimeCoverage | None) -> dict | None:
    if value is None:
        return None
    if isinstance(value, TimeSpan):
        return {"start": _encode_time(value.start), "end": _encode_time(value.end)}

    return {
        "ticks": value.ticks,
        "clock_id": value.clock_id,
        "time_base": [value.time_base.numerator, value.time_base.denominator],
    }


def _stamp(value: dict) -> Timestamp:
    numerator, denominator = value["time_base"]
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        raise ContractError("Expected an integer time base with a positive denominator")

    return Timestamp(
        value["ticks"], Fraction(numerator, denominator), value["clock_id"]
    )


def _decode_time(value: dict | None) -> TimeCoverage | None:
    if value is None:
        return None
    if "start" in value:
        return TimeSpan(_stamp(value["start"]), _stamp(value["end"]))

    return _stamp(value)


_CLOCKS = ("capture", "media", "observation")


@dataclass(frozen=True)
class VideoMetadata:
    """Video facts at one index, with distinct source, media and engine clocks.

    The frame index is the producer's original frame number. The ISO frame
    timestamp is a host estimate on some sources and never implies capture time.
    """

    source_id: str | None = None
    frame_index: int | None = None
    frame_timestamp: str | None = None
    capture: TimeCoverage | None = None
    media: TimeCoverage | None = None
    observation: TimeCoverage | None = None
    fps: float | None = None
    measured_fps: float | None = None
    total_frames: int | None = None
    duration_seconds: float | None = None
    comes_from_video_file: bool | None = None
    connection_generation: int | None = None
    set_generation: int | None = None
    reconnected: bool | None = None
    disconnection_duration_ms: float | None = None

    def __post_init__(self):
        for name in _CLOCKS:
            value = getattr(self, name)
            if value is not None and not isinstance(value, (Timestamp, TimeSpan)):
                raise ContractError(f"Invalid clock coverage for {name}")
        for value in (self.source_id, self.frame_timestamp):
            if value is not None and not isinstance(value, str):
                raise ContractError("Expected text for source ID and frame timestamp")
        for value in (
            self.frame_index,
            self.total_frames,
            self.connection_generation,
            self.set_generation,
        ):
            if value is not None and type(value) is not int:
                raise ContractError("Expected integer frame and generation numbers")
        for value in (self.reconnected, self.comes_from_video_file):
            if value is not None and type(value) is not bool:
                raise ContractError("Expected boolean video flags")
        for value in (
            self.fps,
            self.measured_fps,
            self.duration_seconds,
            self.disconnection_duration_ms,
        ):
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value)
            ):
                raise ContractError("Expected finite rates and durations")

    @classmethod
    def from_image(
        cls,
        image: ImageData,
        *,
        sample: SampleContext | None = None,
        temporal: TemporalContext | None = None,
    ) -> "VideoMetadata":
        """Combine native frame facts with the bound input's source and clocks.

        Args:
            image: Image whose frame facts to extract.
            sample: Optional source identity and connection facts.
            temporal: Optional exact event times or spans.

        Returns:
            A detached record with unknown facts left unset.
        """
        video = image.video_metadata
        source = sample.source_metadata if sample else {}
        values = {}
        if video is not None:
            fps = (
                video.fps
                if video.fps and math.isfinite(video.fps) and video.fps > 0
                else None
            )
            measured = video.measured_fps
            values = dict(
                source_id=video.video_identifier,
                frame_index=video.frame_number,
                frame_timestamp=video.frame_timestamp.isoformat(),
                fps=fps,
                measured_fps=(
                    measured
                    if measured and math.isfinite(measured) and measured > 0
                    else None
                ),
                total_frames=video.total_frames,
                comes_from_video_file=video.comes_from_video_file,
            )
            if fps and video.total_frames is not None and video.total_frames > 0:
                values["duration_seconds"] = video.total_frames / fps
        if sample:
            values["source_id"] = sample.source_id
        if temporal:
            values.update(
                capture=temporal.capture_coverage,
                media=temporal.media_coverage,
                observation=temporal.observed_coverage,
            )
        for key in (
            "connection_generation",
            "reconnected",
            "set_generation",
            "disconnection_duration_ms",
        ):
            if key in source:
                values[key] = source[key]

        return cls(**values)

    def to_dict(self) -> dict:
        """Encode all available clocks with exact rational time bases."""
        result = {field.name: getattr(self, field.name) for field in fields(self)}
        for key in _CLOCKS:
            result[key] = _encode_time(result[key])

        return result

    @classmethod
    def from_dict(cls, value: dict) -> "VideoMetadata":
        """Decode a frame record, including point and interval coverage."""
        data = dict(value)
        for key in _CLOCKS:
            data[key] = _decode_time(data.get(key))

        return cls(**data)


def _kind(name: str, record: type, description: str) -> Kind:
    def deserialize(value: Any):
        if isinstance(value, record):
            return value
        if not isinstance(value, dict):
            raise ContractError(f"Expected {name} record or JSON object")
        try:
            return record.from_dict(value)
        except (ValueError, KeyError, TypeError) as error:
            raise ContractError(f"Invalid {name} record") from error

    return Kind(
        name=name,
        description=description,
        validate=lambda value: isinstance(value, record),
        serialize=record.to_dict,
        deserialize=deserialize,
    )


IMAGE_METADATA_KIND = _kind(
    "image_metadata", ImageMetadata, "Image dimensions and frame mappings."
)
VIDEO_METADATA_KIND = _kind(
    "video_metadata", VideoMetadata, "Video source, frame, clocks and connection state."
)
