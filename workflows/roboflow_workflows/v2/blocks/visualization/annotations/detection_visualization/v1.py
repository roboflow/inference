"""Boxes then labels: ``roboflow_core/detection_visualization@v1``.

One step for the common pair ``bounding_box_visualization@v1`` followed by
``label_visualization@v2`` on the same predictions. Each implementation uses
the box and label painters of its quality on one canvas::

    image ──▶ one copy, one row read ──▶ boxes (row order) ──▶ labels (row order) ──▶ image

Occlusion is global: every box is drawn before any label, so a later row's
box never covers an earlier row's label. Labels, palette, text style, anchors
and frame mapping are exactly those of the label block; box widths and
roundness are those of the box block. Inputs and predictions are not changed.
The output is a new image; the intermediate boxed image is an owned copy.
CUDA writes on the caller stream finish before return, including empty inputs
and failures after work has been queued.
"""

from typing import Any, Dict

import torch
from pydantic import Field, StrictInt, model_validator
from roboflow_workflows.v2.blocks import workload as work
from roboflow_workflows.v2.blocks.visualization.annotations.anchors import (
    CENTER_OF_MASS,
    box_anchors,
    mass_centres,
)
from roboflow_workflows.v2.blocks.visualization.annotations.base import (
    annotated,
    canvas_of,
)
from roboflow_workflows.v2.blocks.visualization.annotations.bounding_box_visualization.v1 import (
    _CHECKS as _BOX_CHECKS,
)
from roboflow_workflows.v2.blocks.visualization.annotations.bounding_box_visualization.v1 import (
    BLOCK_TYPE as BOX_BLOCK_TYPE,
)
from roboflow_workflows.v2.blocks.visualization.annotations.bounding_box_visualization.v1 import (
    AccurateBoundingBoxes,
    FastBoundingBoxes,
)
from roboflow_workflows.v2.blocks.visualization.annotations.colors import parse_color
from roboflow_workflows.v2.blocks.visualization.annotations.label_visualization.v2 import (
    _CHECKS as _LABEL_CHECKS,
)
from roboflow_workflows.v2.blocks.visualization.annotations.label_visualization.v2 import (
    BLOCK_TYPE as LABEL_BLOCK_TYPE,
)
from roboflow_workflows.v2.blocks.visualization.annotations.label_visualization.v2 import (
    AccurateLabels,
    FastLabels,
    LabelVisualizationBlock,
    _effective_scale,
    label_texts,
)
from roboflow_workflows.v2.blocks.visualization.annotations.params import (
    Number,
    check_literals,
    row_colors,
)
from roboflow_workflows.v2.blocks.visualization.annotations.rows import (
    boxes_of,
    dense_masks_of,
    has_masks,
    placed_in,
    read_rows,
)
from roboflow_workflows.v2.blocks.visualization.annotations.text import (
    TextStyle,
    detection_labels,
)
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.image_kinds import IMAGE_KIND
from roboflow_workflows.v2.data.kinds import FLOAT_KIND, INTEGER_KIND
from roboflow_workflows.v2.engine.declaration import Block, Output, Ref
from roboflow_workflows.v2.engine.implementations import Implementation

BLOCK_TYPE = "roboflow_core/detection_visualization@v1"


class AccurateDetections(Implementation):
    """Run the accurate box implementation, then the accurate label one.

    Pixels equal ``bounding_box_visualization@v1`` chained into
    ``label_visualization@v2`` with the same parameters, both accurate.
    """

    name = "accurate"
    quality = ("accurate",)

    def __init__(self) -> None:
        self._boxes = AccurateBoundingBoxes()
        self._labels = AccurateLabels()

    def run(
        self,
        *,
        image: ImageData,
        predictions: Any,
        color_palette: str,
        palette_size: int,
        custom_colors: Any,
        color_axis: str,
        text: str,
        text_position: str,
        text_color: str,
        text_size_mode: str,
        text_scale: float,
        text_thickness: int,
        text_padding: int,
        border_radius: int,
        mask_quality: str,
        thickness: int,
        roundness: float,
    ) -> Dict[str, Any]:
        """Draw every box, then every label of ``predictions`` on a copy of ``image``.

        Args:
            image: RGB image; not modified.
            predictions: A box carrier (see ``rows``).
            color_palette: Palette name; shared by boxes and labels.
            palette_size: Matplotlib sample count.
            custom_colors: ``CUSTOM`` palette colors.
            color_axis: ``CLASS``, ``INDEX`` or ``TRACK``.
            text: Text option or ``bboxes_metadata`` key (label block).
            text_position: Anchor of each label.
            text_color: Text color.
            text_size_mode: ``Manual`` or ``Automatic``.
            text_scale: Font scale.
            text_thickness: Text stroke width.
            text_padding: Background padding.
            border_radius: Background corner radius.
            mask_quality: Mask quality for ``Area`` and ``CENTER_OF_MASS``.
            thickness: Box outline width.
            roundness: Box corner roundness in [0, 1].

        Returns:
            ``image``: the new annotated image.

        Raises:
            ValueError: On invalid parameters, before anything is drawn, or
                on any error of the box or label block for these predictions.
        """
        values = dict(
            text_position=text_position,
            text_color=text_color,
            text_size_mode=text_size_mode,
            text_scale=text_scale,
            text_thickness=text_thickness,
            text_padding=text_padding,
            border_radius=border_radius,
            mask_quality=mask_quality,
            thickness=thickness,
            roundness=roundness,
        )
        for name, check in {**_BOX_CHECKS, **_LABEL_CHECKS}.items():
            check(values[name])

        # The primitives queue writes on the caller stream. Retain their
        # intermediates and finish those writes even on a later error.
        stream = (
            torch.cuda.current_stream(image.device)
            if image.device.type == "cuda"
            else None
        )
        try:
            canvas = self._draw(
                image,
                predictions=predictions,
                color_palette=color_palette,
                palette_size=palette_size,
                custom_colors=custom_colors,
                color_axis=color_axis,
                text=text,
                text_position=text_position,
                text_color=text_color,
                text_size_mode=text_size_mode,
                text_scale=text_scale,
                text_thickness=text_thickness,
                text_padding=text_padding,
                border_radius=border_radius,
                mask_quality=mask_quality,
                thickness=thickness,
                roundness=roundness,
            )
        finally:
            if stream is not None:
                stream.synchronize()
        result = annotated(image, canvas)

        return result

    def _draw(
        self,
        image: ImageData,
        *,
        predictions: Any,
        color_palette: str,
        palette_size: int,
        custom_colors: Any,
        color_axis: str,
        text: str,
        text_position: str,
        text_color: str,
        text_size_mode: str,
        text_scale: float,
        text_thickness: int,
        text_padding: int,
        border_radius: int,
        mask_quality: str,
        thickness: int,
        roundness: float,
    ) -> torch.Tensor:
        # One canvas copy and one row read serve both layers. The steps and
        # error messages mirror the box block's run, then the label block's.
        canvas = canvas_of(image, block=BOX_BLOCK_TYPE)
        boxes = placed_in(
            boxes_of(predictions, block=BOX_BLOCK_TYPE), image, block=BOX_BLOCK_TYPE
        )
        rows = read_rows(boxes)

        colors = row_colors(
            rows.class_id,
            rows.tracker_ids(),
            color_palette=color_palette,
            palette_size=palette_size,
            custom_colors=custom_colors,
            color_axis=color_axis,
        )
        if len(rows) == 0:
            return canvas
        self._boxes._draw_boxes(
            canvas,
            xyxy=rows.xyxy.astype(int),
            colors=colors,
            thickness=thickness,
            roundness=roundness,
        )

        needs_masks = text_position == CENTER_OF_MASS or text == "Area"
        masks = None
        if needs_masks and has_masks(predictions):
            dense = dense_masks_of(
                predictions, quality=mask_quality, block=LABEL_BLOCK_TYPE
            )
            masks = placed_in(dense, image, block=LABEL_BLOCK_TYPE).mask
        if text_position == CENTER_OF_MASS:
            if masks is None:
                raise ValueError(
                    f"{LABEL_BLOCK_TYPE}: text_position CENTER_OF_MASS needs "
                    "instance masks; these predictions have none"
                )
            anchors = mass_centres(masks)
        else:
            anchors = box_anchors(rows.xyxy, text_position)

        style = TextStyle(
            scale=_effective_scale(
                text_scale, mode=text_size_mode, size_hw=image.size_hw
            ),
            thickness=text_thickness,
            padding=text_padding,
            border_radius=border_radius,
        )
        labels = detection_labels(
            label_texts(rows, text, masks=masks, block=LABEL_BLOCK_TYPE),
            anchors,
            position=text_position,
            style=style,
            background_rgb=[tuple(color) for color in colors.tolist()],
            text_rgb=parse_color(text_color, field="text_color"),
        )
        self._labels._paint_labels(canvas, labels)

        return canvas


class FastDetections(AccurateDetections):
    """Run the fast box implementation, then the fast label one.

    Same order, parameters and frame mapping as the accurate implementation.
    Pixels can differ from it (see ``DetectionVisualizationBlock``).
    """

    name = "fast"
    quality = ("fast",)

    def __init__(self) -> None:
        self._boxes = FastBoundingBoxes()
        self._labels = FastLabels()


class DetectionVisualizationBlock(Block):
    """Draw each detection's box, then its label, onto a copy of the image.

    Equivalent to ``bounding_box_visualization@v1`` followed by
    ``label_visualization@v2`` with the same palette, in one step. All boxes
    are drawn in row order first, then all labels in row order.

    The default accurate implementation equals that chain of accurate
    implementations pixel for pixel. The fast implementation chains the fast
    ones: square boxes are drawn as tensor border bands whose corner joins,
    borders and pixel rounding can rasterize differently from OpenCV
    (rounded boxes use the accurate renderer); opaque single-line labels are
    pasted from cached sprites. Label texts, row order, palette, text style,
    anchors and frame mapping are the same in both. Fast output is not
    guaranteed to equal accurate output, nor to be faster on every input.

    Example: ``text="Class and Confidence"`` draws 2 px class-colored boxes
    and writes ``"car 0.93"`` above each box's top-left corner.
    """

    type = BLOCK_TYPE
    workload = work.VISUALIZATION
    implementations = (AccurateDetections, FastDetections)
    prunable = True
    metadata = {
        "name": "Detection Visualization",
        "section": "visualization",
    }
    outputs = {
        "image": Output(
            IMAGE_KIND,
            source="image",
            description=(
                "New annotated image with the input's identity, frame, source, "
                "time and parent row."
            ),
        ),
    }

    class Params(LabelVisualizationBlock.Params):
        thickness: StrictInt | Ref(INTEGER_KIND) = Field(
            default=2,
            description="Box outline width in pixels; >= 1.",
            examples=[2, "$inputs.thickness"],
        )
        roundness: Number | Ref(FLOAT_KIND) = Field(
            default=0.0,
            description="Box corner roundness in [0, 1]; 0 draws square corners.",
            examples=[0.0, 0.5, "$inputs.roundness"],
        )

        # The label block's copy_image, palette and label validators are
        # inherited; this one adds the box parameters.
        @model_validator(mode="after")
        def _check_box_literals(self) -> "DetectionVisualizationBlock.Params":
            check_literals(self.__dict__, _BOX_CHECKS)

            return self
