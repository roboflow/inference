from collections import deque
from itertools import islice
from typing import List, Literal, Type

from pydantic import ConfigDict
from roboflow_workflows.core_steps.common.workload_presets import (
    STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS,
)
from roboflow_workflows.core_steps.fusion.image_stack.v1 import (
    MAX_RESOLUTION_HEIGHT,
    MAX_RESOLUTION_WIDTH,
    MAX_STACK_SIZE,
)
from roboflow_workflows.core_steps.fusion.image_stack.v1 import (
    BlockManifest as V1Manifest,
)
from roboflow_workflows.core_steps.fusion.image_stack.v1 import (
    ImageStackBlockV1,
    _compress_frame,
)
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    RuntimeRestriction,
    WorkOperation,
)
from roboflow_workflows.prototypes.block import (
    BlockResult,
    DependentResource,
    WorkflowBlockManifest,
    actual_restrictions_of,
)


class BlockManifest(V1Manifest):
    model_config = ConfigDict(
        json_schema_extra={
            **V1Manifest.model_config["json_schema_extra"],
            "version": "v2",
            "long_description": V1Manifest.model_config["json_schema_extra"][
                "long_description"
            ]
            + "\n\nWhen stack_size decreases, the stack retains the newest frames within the new limit.",
        }
    )
    type: Literal["roboflow_core/image_stack@v2"]

    def discover_work_operations(self) -> List[WorkOperation]:
        return [WorkOperation.IMAGE_ENCODING, WorkOperation.TEMPORAL_BUFFERING]

    def get_actual_restrictions(
        self, *, ignore_environment_restrictions: bool = False
    ) -> Discovery[RuntimeRestriction]:
        return actual_restrictions_of(
            declared=list(STATEFUL_VIDEO_TEMPORAL_RESTRICTIONS),
            node_id=f"$steps.{getattr(self, 'name', '')}",
            ignore_environment_restrictions=ignore_environment_restrictions,
        )

    def discover_dependent_resources(self) -> List[DependentResource]:
        return []


class ImageStackBlockV2(ImageStackBlockV1):
    @classmethod
    def get_manifest(cls) -> Type[WorkflowBlockManifest]:
        return BlockManifest

    def run(
        self,
        image: WorkflowImageData,
        stack_size: int,
        resolution_width: int,
        resolution_height: int,
        clear: bool,
    ) -> BlockResult:
        """Append a frame to its video stack and return the newest frames first.

        Args:
            image (WorkflowImageData): Video frame to compress and store.
            stack_size (int): Maximum number of frames to keep.
            resolution_width (int): Maximum width of a compressed frame.
            resolution_height (int): Maximum height of a compressed frame.
            clear (bool): Whether to discard previous frames before appending.

        Returns:
            BlockResult: Newest-first JPEG frames and their count.
        """
        stack_size = max(1, min(stack_size, MAX_STACK_SIZE))
        resolution_width = max(64, min(resolution_width, MAX_RESOLUTION_WIDTH))
        resolution_height = max(64, min(resolution_height, MAX_RESOLUTION_HEIGHT))

        video_id = image.video_metadata.video_identifier

        buf = self._buffers.get(video_id)
        if buf is None:
            buf = deque(maxlen=stack_size)
            self._buffers[video_id] = buf
        elif buf.maxlen != stack_size:
            # The leftmost frames are the newest and must survive a shrink.
            buf = deque(islice(buf, stack_size), maxlen=stack_size)
            self._buffers[video_id] = buf

        if clear:
            buf.clear()

        compressed = _compress_frame(
            image.numpy_image,
            max_width=resolution_width,
            max_height=resolution_height,
        )
        buf.appendleft(compressed)

        frames = list(buf)
        return {
            "frames": frames,
            "frames_count": len(frames),
        }
