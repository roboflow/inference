"""Oriented box outlines and optional front markers in the image frame."""

from typing import Any

import torch
from pydantic import Field, StrictInt
from roboflow_workflows.v2.blocks import workload as work
from roboflow_workflows.v2.blocks.visualization.annotations.base import (
    annotated,
    canvas_of,
)
from roboflow_workflows.v2.blocks.visualization.annotations.colors import parse_color
from roboflow_workflows.v2.blocks.visualization.annotations.rows import placed_in
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.image_kinds import IMAGE_KIND
from roboflow_workflows.v2.data.oriented import (
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
)
from roboflow_workflows.v2.engine.declaration import Block, BlockParams, Output, Ref


class OrientedBoxVisualization(Block):
    """Draw ordered quadrilaterals and mark their fronts when heading is known."""

    type = "roboflow_core/oriented_box_visualization@v1"
    workload = work.VISUALIZATION
    prunable = True
    metadata = {"name": "Oriented Box Visualization", "section": "visualization"}
    outputs = {
        "image": Output(
            IMAGE_KIND,
            source="image",
            description="Annotated RGB image in the original frame.",
        )
    }

    class Params(BlockParams):
        image: Ref(IMAGE_KIND) = Field(description="Image to annotate.")
        predictions: Ref(ORIENTED_OBJECT_DETECTION_PREDICTION_KIND) = Field(
            description="Rotated rectangles or ordered quadrilaterals."
        )
        color: str = Field(
            default="#00FF00",
            description="Outline and heading color in RGB hex or named form.",
        )
        thickness: StrictInt = Field(
            default=2, ge=1, le=16, description="Stroke width in pixels."
        )
        show_heading: bool = Field(
            default=True,
            description="Draw a line from the center to the front edge when a heading is available.",
        )

    def run(
        self,
        *,
        image: ImageData,
        predictions: Any,
        color: str = "#00FF00",
        thickness: int = 2,
        show_heading: bool = True,
    ) -> dict:
        """Draw a fresh canvas on the input device.

        Args:
            image: Source image, left unchanged.
            predictions: Oriented detections to place in the image.
            color: Color shared by all outlines and front markers.
            thickness: Stroke width along the minor axis of each segment.
            show_heading: Draw center-to-front markers when available.

        Returns:
            A new RGB image with the source frame and metadata.
        """
        return render_oriented_boxes(
            image=image,
            predictions=predictions,
            color=color,
            thickness=thickness,
            show_heading=show_heading,
            stroke_mask=_stroke_mask,
        )


def render_oriented_boxes(
    *,
    image: ImageData,
    predictions: Any,
    color: str,
    thickness: int,
    show_heading: bool,
    stroke_mask,
) -> dict:
    """Share placement and compositing with optional segment rasterizers."""
    rgb = parse_color(color, field="color")
    boxes = placed_in(predictions, image, block=OrientedBoxVisualization.type)
    canvas = canvas_of(image, block=OrientedBoxVisualization.type)
    if not len(boxes):
        return annotated(image, canvas)

    corners = boxes.xyxyxyxy.to(device=canvas.device, dtype=torch.float32)
    starts, ends = corners, corners.roll(-1, dims=1)
    if show_heading and boxes.heading is not None:
        positive = (corners[:, 1] + corners[:, 2]) * 0.5
        negative = (corners[:, 0] + corners[:, 3]) * 0.5
        front = torch.where(
            boxes.heading.to(canvas.device)[:, None], positive, negative
        )
        starts = torch.cat((starts, corners.mean(1, keepdim=True)), dim=1)
        ends = torch.cat((ends, front[:, None]), dim=1)

    mask = stroke_mask(
        starts.flatten(0, 1), ends.flatten(0, 1), image.size_hw, thickness
    )
    for channel, component in zip(canvas, rgb):
        channel.masked_fill_(mask, component)

    return annotated(image, canvas)


def _stroke_mask(starts, ends, size_hw, thickness):
    """Sample each segment along its dominant axis without reading device scalars."""
    height, width = size_hw
    device = starts.device
    # Off-screen samples all write to one extra pixel, avoiding a device sync
    # to determine the length of a filtered index vector.
    mask = torch.zeros(height * width + 1, device=device, dtype=torch.bool)
    extent = max(height, width)
    major = torch.arange(extent, device=device)[None, :, None]
    offsets = torch.arange(thickness, device=device) - (thickness - 1) // 2
    # Bound temporary storage even for dense predictions and long offscreen edges.
    chunk = max(1, 262144 // (extent * thickness))
    for a, b in zip(starts.round().split(chunk), ends.round().split(chunk)):
        steep = (b[:, 1] - a[:, 1]).abs() > (b[:, 0] - a[:, 0]).abs()
        steep = steep[:, None, None]
        # For steep lines sample y and interpolate x, otherwise the reverse.
        a = torch.where(steep, a[:, None].flip(2), a[:, None])
        b = torch.where(steep, b[:, None].flip(2), b[:, None])
        origin, limit = a[:, :, :1], b[:, :, :1]
        span = limit - origin
        ratio = (major - origin) / torch.where(span == 0, 1.0, span)
        minor = torch.lerp(a[:, :, 1:], b[:, :, 1:], ratio).round().long() + offsets
        x = torch.where(steep, minor, major)
        y = torch.where(steep, major, minor)
        valid = (major >= torch.minimum(origin, limit)) & (
            major <= torch.maximum(origin, limit)
        )
        valid = valid & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        indices = torch.where(valid, y * width + x, height * width)
        mask.index_fill_(0, indices.flatten(), True)

    return mask[:-1].view(height, width)
