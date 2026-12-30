"""Single-object visual seeds shared by the NumPy and tensor SAM3 video blocks."""

import re
from contextlib import contextmanager
from typing import Annotated, Any, Iterator, Optional, Union

import supervision as sv
from pydantic import AfterValidator, Field, StrictFloat, TypeAdapter
from roboflow_workflows.core_steps.models.foundation.segment_anything_common.streaming_video import (
    PromptMode,
    VideoSessionBookkeeping,
    decide_prompt_vs_track,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import WorkflowImageData
from roboflow_workflows.execution_engine.entities.types import (
    DICTIONARY_KIND,
    LIST_OF_VALUES_KIND,
    Selector,
)


def _validate_xyxy(box: list[float]) -> list[float]:
    x1, y1, x2, y2 = box
    if not (x1 < x2 and y1 < y2):
        raise ValueError("box requires x1 < x2 and y1 < y2.")

    return box


def _validate_rle(mask: dict) -> dict:
    size = mask.get("size")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(n) is not int or n <= 0 for n in size)
    ):
        raise ValueError("mask size must be [height, width] in positive pixels.")

    counts = mask.get("counts")
    if isinstance(counts, str):
        # Each signed COCO run ends with a character in the range '0' to 'O'.
        if not re.fullmatch(r"(?:[P-o]{0,6}[0-O])+", counts):
            raise ValueError("mask counts must be a valid compressed COCO RLE string.")
    elif (
        not isinstance(counts, list)
        or any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) != size[0] * size[1]
    ):
        raise ValueError("mask counts must be non-negative runs covering its size.")

    return mask


_XYXY = Annotated[
    list[Annotated[StrictFloat, Field(allow_inf_nan=False)]],
    Field(min_length=4, max_length=4),
    AfterValidator(_validate_xyxy),
]
_RLE = Annotated[dict[str, Any], AfterValidator(_validate_rle)]
_BOX_ADAPTER = TypeAdapter(_XYXY)
_MASK_ADAPTER = TypeAdapter(_RLE)

BoxInput = Annotated[
    Optional[Union[_XYXY, Selector(kind=[LIST_OF_VALUES_KIND])]],
    Field(
        description=(
            "One XYXY box in frame pixels, overlapping at least one pixel on each "
            "axis. Normalized coordinates are unsupported. Labeled points refine "
            "the same object. Use first_frame for this box. Use boxes for "
            "detector predictions."
        ),
        examples=[[12, 8, 35, 30], "$inputs.seed_box"],
        json_schema_extra={"relevant_for": {"tracking_mode": {"values": ["visual"]}}},
    ),
]
MaskInput = Annotated[
    Optional[Union[_RLE, Selector(kind=[DICTIONARY_KIND])]],
    Field(
        description=(
            "One COCO RLE mask with size [height, width] matching the frame and "
            "compressed string or uncompressed integer counts. Include at least "
            "one foreground pixel. Use the mask on its own with first_frame."
        ),
        examples=[{"size": [3, 4], "counts": [4, 3, 5]}, "$inputs.seed_mask"],
        json_schema_extra={"relevant_for": {"tracking_mode": {"values": ["visual"]}}},
    ),
]


def _validate_single_object_seed(
    *, tracking_mode, box, mask, boxes, points, prompt_mode
) -> None:
    if box is None and mask is None:
        return

    if tracking_mode != "visual":
        raise ValueError(
            "Remove box and mask from concept mode or select visual tracking mode."
        )
    if prompt_mode != "first_frame":
        raise ValueError("A box or mask seed requires prompt_mode=first_frame.")
    if mask is not None and any(v is not None for v in (box, boxes, points)):
        raise ValueError("mask cannot be combined with box, boxes or points.")
    if box is not None and boxes is not None:
        raise ValueError("box cannot be combined with the boxes prediction selector.")


def _prepare_visual_frame(
    image: WorkflowImageData,
    *,
    session: Optional[VideoSessionBookkeeping],
    prompt_mode: PromptMode,
    prompt_interval: int,
    has_prompts: bool,
) -> tuple[VideoSessionBookkeeping, bool]:
    """Return the session for this frame and whether the frame consumes a prompt.

    A new session object means the stored one is stale: the caller must drop it
    before it validates the seed or prompts the tracker.
    """
    session = session or VideoSessionBookkeeping()
    reset, prompt = decide_prompt_vs_track(
        session=session,
        frame_number=image.video_metadata.frame_number or 0,
        prompt_mode=prompt_mode,
        prompt_interval=prompt_interval,
        has_prompts=has_prompts,
    )
    if reset:
        session = VideoSessionBookkeeping()

    return session, prompt


@contextmanager
def _seed_input_errors() -> Iterator[None]:
    """Report a ValueError about a seed the caller supplied as a runtime input error."""
    try:
        yield
    except ValueError as error:
        # RuntimeInputError passes through the executor unwrapped: servers answer 400.
        raise RuntimeInputError(
            public_message=f"Invalid SAM3 video seed: {error}",
            context="workflow_execution | step_execution",
            inner_error=error,
        ) from error


def _single_object_prompt(*, box, mask, image: WorkflowImageData) -> dict:
    """Return the tracker kwargs for a box or mask seed checked against this frame."""
    with _seed_input_errors():
        kwargs = _frame_checked_seed(box=box, mask=mask, image=image)

    return kwargs


def _frame_checked_seed(*, box, mask, image: WorkflowImageData) -> dict:
    if box is not None:
        box = _BOX_ADAPTER.validate_python(box)
        x1, y1, x2, y2 = box
        height, width = image._read_shape_without_materialization()
        if (height, width) != (1, 1) and 0 <= min(x1, y1) and max(x2, y2) <= 1:
            raise ValueError(
                "box requires pixel coordinates; normalized coordinates are unsupported."
            )
        if min(x2, width) - max(x1, 0) < 1 or min(y2, height) - max(y1, 0) < 1:
            raise ValueError(
                "box must overlap the frame by at least one pixel on each axis."
            )

        return {"box": box}
    if mask is None:
        return {}

    mask = _MASK_ADAPTER.validate_python(mask)
    height, width = image._read_shape_without_materialization()
    if mask["size"] != [height, width]:
        raise ValueError(
            f"mask size {mask['size']} must match frame {[height, width]}."
        )

    try:
        decoded = sv.rle_to_mask(mask["counts"], resolution_wh=(width, height))
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Invalid mask counts for frame {[height, width]}.") from error

    if not decoded.any():
        raise ValueError("mask must contain at least one foreground pixel.")

    return {"mask": decoded}
