"""Frame metadata through native transformation, execution, wire and recording."""

import json
from dataclasses import FrozenInstanceError
from datetime import datetime
from fractions import Fraction

import pytest
import torch
from roboflow_workflows.execution_engine.entities.base import (
    VideoMetadata as LegacyVideo,
)
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.blocks.image.media_metadata import (
    ImageMetadataBlock,
    VideoMetadataBlock,
)
from roboflow_workflows.v2.data.batch import (
    EntryMetadata,
    InputValue,
    SampleContext,
    TemporalContext,
    TimeSpan,
    Timestamp,
)
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.media_metadata import (
    IMAGE_METADATA_KIND,
    VIDEO_METADATA_KIND,
    ImageMetadata,
    VideoMetadata,
)
from roboflow_workflows.v2.engine.compilation import compile_workflow
from roboflow_workflows.v2.engine.recording import CodecRegistry
from roboflow_workflows.v2.recording_codecs import NATIVE_RECORDING_CODECS

from tests.v2.support.recording.codecs import MemoryBlobs


def test_still_metadata_never_reads_pixels_or_invents_timing():
    image = ImageData.from_tensor(
        torch.empty((3, 10, 12), dtype=torch.uint8, device="meta"), image_id="still"
    )
    geometry = ImageMetadataBlock().run(image=image)["image_metadata"]
    assert (geometry.width, geometry.height, geometry.channels) == (12, 10, 3)
    assert geometry.root is image.root and geometry.parent is image.parent
    video = VideoMetadataBlock().run(image=image)["video_metadata"]
    assert all(value is None for value in video.to_dict().values())
    with pytest.raises(FrozenInstanceError):
        geometry.width = 3
    with pytest.raises(FrozenInstanceError):
        video.fps = 3


def test_compiled_metadata_preserves_transforms_and_separate_clocks():
    image = ImageData.from_tensor(
        torch.zeros((3, 30, 40), dtype=torch.uint8),
        image_id="root",
        video_metadata=LegacyVideo(
            video_identifier="camera",
            frame_number=23,
            frame_timestamp=datetime(2026, 12, 23),
            fps=10,
            total_frames=120,
            comes_from_video_file=True,
        ),
    )
    crop = image.crop((4, 6, 24, 16), image_id="crop").resize((5, 10), image_id="small")
    sample = SampleContext(
        "front", source_metadata={"connection_generation": 2, "reconnected": True}
    )
    observed = Timestamp(99999, Fraction(1, 1000000), "engine.monotonic")
    media = TimeSpan(
        Timestamp(200, Fraction(1, 90), "track"),
        Timestamp(209, Fraction(1, 90), "track"),
    )
    capture = Timestamp(100, Fraction(1, 100), "sensor")
    context = TemporalContext(observed, media, capture)
    value = InputValue(
        crop, metadata=EntryMetadata(sample={(): sample}, temporal={(): context})
    )
    names = ("video_metadata", "image_metadata")
    definition = {
        "version": "2.0",
        "inputs": [{"type": "WorkflowImage", "name": "frame"}],
        "steps": [
            {"type": f"roboflow_core/{name}@v1", "name": name, "image": "$inputs.frame"}
            for name in names
        ],
        "outputs": [
            {"type": "JsonField", "name": name, "selector": f"$steps.{name}.{name}"}
            for name in names
        ],
    }
    plan = compile_workflow(definition, catalogue=create_catalogue())
    with plan.create_session() as session:
        result = session.run({"frame": value})
    row = result.rows()[0]
    geometry = row["image_metadata"]
    assert geometry.image_id == "small"
    assert (geometry.height, geometry.width) == (5, 10)
    assert geometry.parent.frame_id == "crop"
    assert geometry.root.frame_id == "root"
    assert geometry.root.map_xy(1, 2) == (6, 10)
    video = row["video_metadata"]
    assert video.source_id == "front"
    assert video.frame_index == 23 and video.duration_seconds == 12
    assert (video.observation, video.media, video.capture) == (observed, media, capture)
    assert video.connection_generation == 2 and video.reconnected
    wire = json.loads(json.dumps(result.rows(serialize=True)))[0]
    for kind in (IMAGE_METADATA_KIND, VIDEO_METADATA_KIND):
        assert kind.to_payload(wire[kind.name]) == row[kind.name]


def test_native_recording_preserves_metadata_without_image_storage():
    image = ImageData.from_tensor(torch.zeros((3, 8, 8), dtype=torch.uint8))
    records = [
        ImageMetadata.from_image(image),
        VideoMetadata(frame_index=3, media=Timestamp(2, Fraction(1, 30), "video")),
    ]
    registry = CodecRegistry(NATIVE_RECORDING_CODECS)
    blobs = MemoryBlobs()
    node = json.loads(json.dumps(registry.encoder(blobs, location="m").encode(records)))
    restored = registry.decoder(blobs, location="m").decode(node)
    assert restored == records
