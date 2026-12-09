"""Exercise the JSON boundary used to write video processor frame events."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pycocotools import mask as mask_utils
from roboflow_workflows.core_steps.common import serializers, serializers_tensor
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.models.foundation.segment_anything2_video import (
    v1 as sam2,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything2_video import (
    v1_tensor as sam2_tensor,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything3_video import (
    v1 as sam3,
)
from roboflow_workflows.core_steps.models.foundation.segment_anything3_video import (
    v1_tensor as sam3_tensor,
)

from tests.workflows.unit_tests.core_steps.models.foundation.test_segment_anything3_video import (
    _make_box_detections,
    _make_frame,
    _make_tensor_box_detections,
)


@pytest.mark.parametrize("tensor", [False, True], ids=["numpy", "tensor"])
@pytest.mark.parametrize("tracker", ["sam2", "sam3-visual", "sam3-concept"])
@pytest.mark.parametrize("output_format", [None, "rle"])
def test_video_mask_wire_format(tensor, tracker, output_format, monkeypatch):
    mask = np.zeros((8, 12), dtype=bool)
    mask[1:6, 1:6] = True
    mask[3, 3] = False
    mask[2:4, 8:10] = True
    model = MagicMock()
    frame = _make_frame(shape=(*mask.shape, 3))
    boxes = _make_tensor_box_detections() if tensor else _make_box_detections()
    args = dict(images=[frame], boxes=[boxes], threshold=0.0)
    if tracker == "sam2":
        module = sam2_tensor if tensor else sam2
        block_type = module.SegmentAnything2VideoBlockV1
        args.update(
            model_id="sam2video/small", prompt_mode="first_frame", prompt_interval=30
        )
    else:
        module = sam3_tensor if tensor else sam3
        block_type = module.SegmentAnything3VideoBlockV1
        args.update(
            model_id="sam3video",
            tracking_mode=tracker.split("-")[1],
            class_names=["vehicle"],
        )
    if tensor:
        monkeypatch.setattr(module, "WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION", "dense")
    if tracker == "sam3-concept":
        model.prompt.return_value = SimpleNamespace(
            masks=mask[None],
            object_ids=np.array([7]),
            scores=np.array([0.8]),
            boxes=np.array([[1, 1, 9, 5]]),
            prompt_to_object_ids={"vehicle": [7]},
            state_dict={},
        )
    else:
        model.prompt.return_value = mask[None], np.array([7]), {}

    block = block_type(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    monkeypatch.setattr(block, "_get_model", lambda model_id: model)
    if output_format:
        args["output_format"] = output_format
    result = block.run(**args)[0]["predictions"]
    serializer = serializers_tensor if tensor else serializers
    event = json.loads(json.dumps(serializer.serialize_wildcard_kind(value=result)))
    (prediction,) = event["predictions"]
    assert prediction["tracker_id"] == 7
    assert event["image"] == {"height": 8, "width": 12}
    if output_format == "rle":
        assert "points" not in prediction
        np.testing.assert_array_equal(mask_utils.decode(prediction["rle_mask"]), mask)
        assert serializer.serialise_rle_sv_detections(result) == event
    else:
        assert "rle_mask" not in prediction
        assert {(p["x"], p["y"]) for p in prediction["points"]} == {
            (1, 1),
            (1, 5),
            (5, 5),
            (5, 1),
        }
