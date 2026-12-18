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
from roboflow_workflows.execution_engine.core import ExecutionEngine

from tests.workflows.unit_tests.core_steps.models.foundation.test_segment_anything3_video import (
    _make_box_detections,
    _make_frame,
    _make_tensor_box_detections,
)


def _run_tracker(tracker, tensor, masks, output_format, monkeypatch):
    """Run one frame through a tracker block whose model returns ``masks``."""
    object_ids = np.array([7] * len(masks))
    model = MagicMock()
    frame = _make_frame(shape=(*masks.shape[1:], 3))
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
            masks=masks,
            object_ids=object_ids,
            scores=np.array([0.8] * len(masks)),
            boxes=np.array([[1, 1, 9, 5]] * len(masks)).reshape(-1, 4),
            prompt_to_object_ids={"vehicle": object_ids.tolist()},
            state_dict={},
        )
    else:
        model.prompt.return_value = (
            masks,
            object_ids,
            {"object_scores": {7: 0.63}},
        )

    block = block_type(
        model_manager=MagicMock(),
        api_key=None,
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    monkeypatch.setattr(block, "_get_model", lambda model_id: model)
    if output_format:
        args["output_format"] = output_format
    return block.run(**args)[0]["predictions"]


@pytest.mark.parametrize("tensor", [False, True], ids=["numpy", "tensor"])
@pytest.mark.parametrize("tracker", ["sam2", "sam3-visual", "sam3-concept"])
@pytest.mark.parametrize("output_format", [None, "rle"])
def test_video_mask_wire_format(tensor, tracker, output_format, monkeypatch):
    mask = np.zeros((8, 12), dtype=bool)
    mask[1:6, 1:6] = True
    mask[3, 3] = False
    mask[2:4, 8:10] = True
    result = _run_tracker(tracker, tensor, mask[None], output_format, monkeypatch)
    expected_type = (
        "rle-instance-segmentation"
        if output_format == "rle"
        else "instance-segmentation"
    )
    if tensor:
        assert result.image_metadata["prediction_type"] == expected_type
    elif output_format == "rle":
        assert result["prediction_type"].tolist() == [expected_type]
    serializer = serializers_tensor if tensor else serializers
    serialize = (
        serializer.serialise_rle_sv_detections
        if output_format == "rle"
        else serializer.serialise_sv_detections
    )
    event = json.loads(json.dumps(serialize(result)))
    (prediction,) = event["predictions"]
    expected_confidence = 0.8 if tracker == "sam3-concept" else 0.91
    assert prediction["confidence"] == pytest.approx(expected_confidence)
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


@pytest.mark.parametrize("tensor", [False, True], ids=["numpy", "tensor"])
@pytest.mark.parametrize("tracker", ["sam2", "sam3-visual", "sam3-concept"])
def test_video_rle_serializes_frame_without_detections(tensor, tracker, monkeypatch):
    masks = np.zeros((0, 8, 12), dtype=bool)
    result = _run_tracker(tracker, tensor, masks, "rle", monkeypatch)
    serializer = serializers_tensor if tensor else serializers
    assert serializer.serialise_rle_sv_detections(result)["predictions"] == []


@pytest.mark.parametrize("module", [sam2, sam2_tensor, sam3, sam3_tensor])
def test_tracker_manifest_appends_output_format(module):
    properties = list(module.BlockManifest.model_json_schema()["properties"])
    assert properties.index("output_format") > properties.index("threshold")
    manifest = module.BlockManifest.model_construct(output_format="rle")
    assert manifest.get_actual_outputs()[0].kind == [
        manifest.rle_kind,
        manifest.polygon_kind,
    ]


@pytest.mark.parametrize("module", [sam2, sam2_tensor, sam3, sam3_tensor])
def test_tracker_manifest_defaults_to_polygon_kind_only(module):
    manifest = module.BlockManifest.model_construct()
    assert manifest.output_format == "polygons"
    assert manifest.get_actual_outputs()[0].kind == [manifest.polygon_kind]


@pytest.mark.parametrize("module", [sam2, sam2_tensor, sam3, sam3_tensor])
def test_tracker_manifest_advertises_both_mask_kinds(module):
    (output,) = module.BlockManifest.describe_outputs()
    assert output.name == "predictions"
    assert output.kind == [
        module.BlockManifest.polygon_kind,
        module.BlockManifest.rle_kind,
    ]


def test_compiled_workflow_serializes_video_masks_as_rle(monkeypatch):
    mask = np.ones((5, 7), dtype=bool)
    mask[2, 3] = False
    model = MagicMock()
    model.prompt.return_value = mask[None], np.array([3]), {}
    for module in (sam3, sam3_tensor):
        monkeypatch.setattr(
            module.SegmentAnything3VideoBlockV1,
            "_get_model",
            lambda self, model_id: model,
        )
    step = {
        "type": "roboflow_core/sam3_video@v1",
        "name": "track",
        "images": "$inputs.image",
        "tracking_mode": "visual",
        "points": [{"x": 1, "y": 1, "positive": True}],
        "output_format": "rle",
    }
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "steps": [
                step,
                {
                    "type": "roboflow_core/mask_area_measurement@v1",
                    "name": "area",
                    "predictions": "$steps.track.predictions",
                },
            ],
            "outputs": [
                {
                    "type": "JsonField",
                    "name": "result",
                    "selector": "$steps.track.predictions",
                },
                {
                    "type": "JsonField",
                    "name": "measured",
                    "selector": "$steps.area.predictions",
                },
            ],
        },
        init_parameters={
            "workflows_core.model_manager": MagicMock(),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )
    try:
        frame = _make_frame(shape=(*mask.shape, 3))
        (row,) = engine.run(
            runtime_parameters={"image": [frame]}, serialize_results=True
        )
    finally:
        engine.close()
    assert row["measured"]["predictions"][0]["area_px"] == mask.sum()
    (prediction,) = row["result"]["predictions"]
    assert "points" not in prediction
    np.testing.assert_array_equal(mask_utils.decode(prediction["rle_mask"]), mask)
