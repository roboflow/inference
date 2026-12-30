"""Extract immutable facts for one bound image without copying pixels."""

from pydantic import Field
from roboflow_workflows.v2.blocks import workload as work
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.image_kinds import IMAGE_KIND
from roboflow_workflows.v2.data.media_metadata import (
    IMAGE_METADATA_KIND,
    VIDEO_METADATA_KIND,
    ImageMetadata,
    VideoMetadata,
)
from roboflow_workflows.v2.engine import NoExecutionContextError, get_execution_context
from roboflow_workflows.v2.engine.declaration import Block, BlockParams, Output, Ref


class ImageMetadataBlock(Block):
    """Report the image's dimensions, identity and coordinate transformations."""

    type = "roboflow_core/image_metadata@v1"
    workload = work.DATA_TRANSFORMATION
    outputs = {"image_metadata": Output(IMAGE_METADATA_KIND, source="image")}

    class Params(BlockParams):
        image: Ref(IMAGE_KIND) = Field(description="Image whose geometry to inspect.")

    def run(self, *, image: ImageData) -> dict:
        return {"image_metadata": ImageMetadata.from_image(image)}


class VideoMetadataBlock(Block):
    """Report the bound image's source, original frame index and available clocks."""

    type = "roboflow_core/video_metadata@v1"
    workload = work.DATA_TRANSFORMATION
    outputs = {"video_metadata": Output(VIDEO_METADATA_KIND, source="image")}

    class Params(BlockParams):
        image: Ref(IMAGE_KIND) = Field(
            description="Image whose video context to inspect."
        )

    def run(self, *, image: ImageData) -> dict:
        sample = temporal = None
        try:
            context = get_execution_context()
        except NoExecutionContextError:
            pass
        else:
            index = context.indices[0]
            sample = context.sample_at(index, field="image")
            temporal = context.temporal_at(index, field="image")
        metadata = VideoMetadata.from_image(image, sample=sample, temporal=temporal)

        return {"video_metadata": metadata}
