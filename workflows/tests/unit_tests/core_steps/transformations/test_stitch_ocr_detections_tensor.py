import pytest
import torch
from roboflow_workflows.core_steps.transformations.stitch_ocr_detections import (
    v1_tensor,
    v2_tensor,
)

from inference_models.models.base.object_detection import Detections


@pytest.mark.parametrize("block", [v1_tensor, v2_tensor])
@pytest.mark.parametrize(
    "reading_direction, delimiter, expected",
    [
        ("left_to_right", "", "ab\ncd"),
        ("left_to_right", " ", "a b\nc d"),
        ("right_to_left", " ", "b a\nd c"),
        ("vertical_top_to_bottom", "-", "a-c b-d"),
    ],
)
def test_delimiter_is_not_added_around_the_line_separator(
    block, reading_direction: str, delimiter: str, expected: str
) -> None:
    detections = Detections(
        xyxy=torch.tensor(
            [
                [0, 0, 10, 10],
                [30, 0, 40, 10],
                [0, 30, 10, 40],
                [30, 30, 40, 40],
            ],
            dtype=torch.float32,
        ),
        class_id=torch.zeros(4, dtype=torch.int64),
        confidence=torch.ones(4),
        bboxes_metadata=[{"class": text} for text in "abcd"],
    )

    result = block.stitch_ocr_detections(
        detections, reading_direction=reading_direction, delimiter=delimiter
    )

    assert result == {"ocr_text": expected}
