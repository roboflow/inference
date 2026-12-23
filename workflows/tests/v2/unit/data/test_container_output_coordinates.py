"""Predictions inside container outputs reach the requested coordinate system.

Regression for compiler-schema-types-1: ``dimension_collapse`` declares its
output ``list_of_values``, a kind without a ``convert_output`` hook. Its crop
predictions must still be mapped to root coordinates, as V1 did by data type.
Frame: a 29x47 root, cropped at x=7..27, y=3..13 and resized to 5x10, so
``root_xy = 2 * local_xy + (7, 3)`` (computed by hand).
"""

import torch
from roboflow_workflows.v2.data.frames import FRAME_RECORD_KEY, FrameRef
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.data.kinds import (
    DICTIONARY_KIND,
    INTEGER_KIND,
    LIST_OF_VALUES_KIND,
)
from roboflow_workflows.v2.engine.execution.outputs import _convert

from inference_models.models.base.object_detection import Detections

LOCAL_BOX = [2.0, 1.0, 4.0, 3.0]
ROOT_BOX = [11.0, 5.0, 15.0, 9.0]


def _crop_boxes() -> Detections:
    root = ImageData.from_tensor(
        torch.zeros((3, 29, 47), dtype=torch.uint8), image_id="root"
    )
    crop = root.crop((7, 3, 27, 13), image_id="crop")
    small = crop.resize((5, 10), image_id="small")
    metadata = {FRAME_RECORD_KEY: FrameRef.from_image(small).to_record()}
    boxes = Detections(
        xyxy=torch.tensor([LOCAL_BOX]),
        class_id=torch.zeros(1, dtype=torch.int64),
        confidence=torch.full((1,), 0.9),
        image_metadata=metadata,
    )

    return boxes


def _run(kinds, payload, system):
    converted = _convert(
        kinds,
        payload,
        options={"coordinates_system": system},
        serialize=False,
        location="$steps.c.output",
    )

    return converted


def test_list_of_values_output_maps_nested_predictions_to_root():
    converted = _run([LIST_OF_VALUES_KIND], [_crop_boxes(), _crop_boxes()], "root")

    assert [item.xyxy.tolist() for item in converted] == [[ROOT_BOX], [ROOT_BOX]]


def test_list_of_values_output_maps_nested_predictions_for_parent_default():
    converted = _run([LIST_OF_VALUES_KIND], [_crop_boxes()], "parent")

    assert converted[0].xyxy.tolist() == [ROOT_BOX]


def test_dictionary_output_maps_nested_predictions_to_root():
    converted = _run([DICTIONARY_KIND], {"a": [_crop_boxes()]}, "root")

    assert converted["a"][0].xyxy.tolist() == [ROOT_BOX]


def test_own_coordinates_keep_container_identity():
    payload = [_crop_boxes()]

    converted = _run([LIST_OF_VALUES_KIND], payload, "own")

    assert converted is payload
    assert converted[0].xyxy.tolist() == [LOCAL_BOX]


def test_plain_values_in_containers_pass_through_unchanged():
    payload = [1, {"x": "y"}]

    assert _run([LIST_OF_VALUES_KIND], payload, "root") is payload


def test_non_container_kinds_are_not_walked():
    assert _run([INTEGER_KIND], 3, "root") == 3
