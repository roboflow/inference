"""One workflow through the OBB-aware geometry-writer blocks.

Oriented model on crops -> Detections Filter -> Detections Stitch v2 ->
Detection Offset v2 -> Detections Merge v3, and next to it Dimension Collapse ->
Detections List Roll-Up v2. The model is a fixture with fixed answers; the
Execution Engine compiles the definition, runs it and serializes the outputs.
Runs in the representation of the process (NumPy or tensor).
"""

from copy import deepcopy

import numpy as np
import pytest
from roboflow_workflows.core_steps.transformations.detections_filter.v1 import (
    OPERATIONS_EXAMPLE,
)

from tests.unit_tests.core_steps._oriented_geometry_writers import (
    CLASS_HEADING,
    COS_30,
    HEIGHT,
    SIN_30,
    WIDTH,
    FixtureModelManager,
    box,
    run_workflow,
)

# The image is cropped at (100, 50) and at (150, 50), 200 x 200 px each.
PARENT_ORIGIN = {"offset_x": 0, "offset_y": 0, "width": WIDTH, "height": HEIGHT}
CROP_ZONES = {
    "image": {"width": WIDTH, "height": HEIGHT},
    "predictions": [
        {
            "x": 200.0 + shift,
            "y": 150.0,
            "width": 200.0,
            "height": 200.0,
            "confidence": 0.9,
            "class": "zone",
            "class_id": 0,
            "detection_id": f"zone-{index}",
            "parent_origin": PARENT_ORIGIN,
            "root_parent_origin": PARENT_ORIGIN,
        }
        for index, shift in enumerate((0.0, 50.0))
    ],
}
# A forklift, 120 x 40 px at 30 degrees around (200, 150) of the image, seen in
# both crops (2 px apart), and a pallet seen in the first crop only.
FIRST_CROP = [
    box(100.0, 100.0, 120.0, 40.0, 30.0, detection_id="a"),
    box(
        30.0,
        30.0,
        20.0,
        10.0,
        0.0,
        confidence=0.7,
        class_id=1,
        name="pallet",
        heading=False,
        detection_id="p",
    ),
]
SECOND_CROP = [box(52.0, 100.0, 120.0, 40.0, 30.0, confidence=0.8, detection_id="b")]


def _definition() -> dict:
    only_forklifts = deepcopy(OPERATIONS_EXAMPLE)
    only_forklifts[0]["filter_operation"]["statements"][0]["right_operand"] = {
        "type": "StaticOperand",
        "value": ["forklift"],
    }
    outputs = {
        "stitched": "$steps.stitch.predictions",
        "grown": "$steps.offset.predictions",
        "merged": "$steps.merge.predictions",
        "rolled_up": "$steps.rollup.rolled_up_detections",
    }
    return {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "zones",
                "kind": ["object_detection_prediction"],
            },
        ],
        "steps": [
            {
                "type": "roboflow_core/dynamic_crop@v1",
                "name": "crop",
                "images": "$inputs.image",
                "predictions": "$inputs.zones",
            },
            {
                "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
                "name": "model",
                "images": "$steps.crop.crops",
                "model_id": "forklifts/1",
            },
            {
                "type": "roboflow_core/detections_filter@v1",
                "name": "forklifts",
                "predictions": "$steps.model.predictions",
                "operations": only_forklifts,
            },
            {
                "type": "roboflow_core/detections_stitch@v2",
                "name": "stitch",
                "reference_image": "$inputs.image",
                "predictions": "$steps.forklifts.predictions",
                "overlap_filtering_strategy": "nms",
                "iou_threshold": 0.5,
            },
            {
                "type": "roboflow_core/detection_offset@v2",
                "name": "offset",
                "predictions": "$steps.stitch.predictions",
                "offset_width": 20,
                "offset_height": 10,
            },
            {
                "type": "roboflow_core/detections_merge@v3",
                "name": "merge",
                "predictions": "$steps.offset.predictions",
            },
            {
                "type": "roboflow_core/dimension_collapse@v1",
                "name": "collapse",
                "data": "$steps.forklifts.predictions",
            },
            {
                "type": "roboflow_core/detections_list_rollup@v2",
                "name": "rollup",
                "parent_detection": "$inputs.zones",
                "child_detections": "$steps.collapse.output",
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": name, "selector": selector}
            for name, selector in outputs.items()
        ],
    }


def _run(answer) -> dict:
    (result,) = run_workflow(
        _definition(),
        {
            "image": [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)],
            "zones": [CROP_ZONES],
        },
        FixtureModelManager(answer),
    )
    return result


def test_oriented_detections_flow_through_the_new_block_versions() -> None:
    # when
    result = _run(
        lambda width, height, index: FIRST_CROP if index == 0 else SECOND_CROP
    )

    # then: every output is an oriented prediction of the whole image
    for name, output in result.items():
        assert output["task_type"] == "oriented-object-detection", name
        assert output["image"] == {"width": WIDTH, "height": HEIGHT}, name

    # the pallet was filtered out; of the forklift found twice, NMS on the
    # rotated boxes keeps the more confident copy, moved into the image
    (stitched,) = result["stitched"]["predictions"]
    assert stitched["detection_id"] == "a"
    assert stitched["obb"] == pytest.approx([200.0, 150.0, 120.0, 40.0, np.radians(30)])
    assert (stitched["class"], stitched["heading"]) == ("forklift", True)
    assert result["stitched"]["class_heading"] == CLASS_HEADING

    # 20 px wider and 10 px higher along its own axes
    (grown,) = result["grown"]["predictions"]
    assert grown["obb"] == pytest.approx([200.0, 150.0, 140.0, 50.0, np.radians(30)])
    assert grown["heading"] is True

    # one box in: the same box out, as a class without a front
    (merged,) = result["merged"]["predictions"]
    assert merged["obb"] == pytest.approx(grown["obb"])
    assert (merged["class"], merged["class_id"], merged["heading"]) == (
        "merged_detection",
        0,
        False,
    )
    assert result["merged"]["class_heading"] == {
        **CLASS_HEADING,
        "merged_detection": False,
    }

    # the roll-up merges the two copies into the rotated box around both
    (rolled_up,) = result["rolled_up"]["predictions"]
    assert rolled_up["obb"] == pytest.approx(
        [201.0, 150.0, 120.0 + 2 * COS_30, 40.0 + 2 * SIN_30, np.radians(30)]
    )
    assert (rolled_up["class"], rolled_up["heading"]) == ("forklift", True)
    assert rolled_up["confidence"] == pytest.approx(0.9)


def test_workflow_without_any_detection_gives_empty_oriented_outputs() -> None:
    # when
    result = _run(lambda width, height, index: [])

    # then
    for name, output in result.items():
        assert output["task_type"] == "oriented-object-detection", name
        assert output["predictions"] == [], name
        assert output["image"] == {"width": WIDTH, "height": HEIGHT}, name
        assert output["class_heading"] == CLASS_HEADING, name
