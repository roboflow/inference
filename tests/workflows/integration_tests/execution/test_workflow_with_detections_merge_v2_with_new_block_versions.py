"""Copy of `test_workflow_with_detections_merge_v2.py` with block types bumped to the versions that accept oriented detections.

Only the `type` of the bumped steps differs from the original file, so these tests show that the
new versions keep the behaviour of the previous ones for the inputs the original tests use.
Tests of the original file that do not use a bumped block are left out. The copies are not
registered in the Workflows gallery.

Bumped here: `roboflow_core/detections_merge@v2` to `roboflow_core/detections_merge@v3`.
"""

import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.constants import CLASS_NAMES_KEY
from roboflow_workflows.execution_engine.core import ExecutionEngine

from inference_models.models.base.object_detection import Detections as NativeDetections


@pytest.mark.parametrize("origin", [(40, 30), (0, 0)])
@pytest.mark.parametrize(
    ("box_dtype", "empty"),
    [
        pytest.param(np.float32, False, id="float"),
        pytest.param(np.uint8, False, id="uint8"),
        pytest.param(np.float32, True, id="empty"),
    ],
)
def test_detections_merge_preserves_image_frame(
    origin: tuple[int, int], box_dtype: type, empty: bool
) -> None:
    definition = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": "detections",
                "kind": ["object_detection_prediction"],
                "dimensionality": 1,
            }
        ],
        "steps": [
            {
                "type": "roboflow_core/detections_merge@v3",
                "name": "merge",
                "predictions": "$inputs.detections",
                "class_name": "union",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": frame,
                "selector": "$steps.merge.predictions",
                "coordinates_system": frame,
            }
            for frame in ("own", "parent")
        ],
    }
    frame_metadata = {
        "image_dimensions": [60, 80],
        "parent_id": "crop",
        "parent_coordinates": list(origin),
        "parent_dimensions": [120, 160],
        "root_parent_id": "image",
        "root_parent_coordinates": list(origin),
        "root_parent_dimensions": [120, 160],
    }
    boxes = [] if empty else [[10, 12, 20, 22], [16, 18, 30, 28]]
    confidences = [] if empty else [0.85, 0.95]
    classes = [0] * len(boxes)
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        detections = NativeDetections(
            xyxy=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            confidence=torch.tensor(confidences, dtype=torch.float32),
            class_id=torch.tensor(classes, dtype=torch.long),
            image_metadata={**frame_metadata, CLASS_NAMES_KEY: {0: "object"}},
        )
    else:
        detections = sv.Detections(
            xyxy=np.array(boxes, dtype=box_dtype).reshape(-1, 4),
            confidence=np.array(confidences, dtype=np.float32),
            class_id=np.array(classes, dtype=int),
            data={
                key: np.array([value] * len(boxes))
                for key, value in frame_metadata.items()
            },
            metadata=frame_metadata if empty else {},
        )

    engine = ExecutionEngine.init(workflow_definition=definition, init_parameters={})
    try:
        (registered,) = engine._engine._compiled_workflow.steps.values()
        backend = "v3_tensor" if ENABLE_TENSOR_DATA_REPRESENTATION else "v3"
        assert type(registered.step).__module__.endswith(f".detections_merge.{backend}")
        (result,) = engine.run(
            runtime_parameters={"detections": [detections]}, serialize_results=True
        )
    finally:
        engine.close()

    assert result["own"]["image"] == {"width": 80, "height": 60}
    assert result["parent"]["image"] == {"width": 160, "height": 120}
    if empty:
        assert result["own"]["predictions"] == []
        assert result["parent"]["predictions"] == []
    else:
        (own,) = result["own"]["predictions"]
        (parent,) = result["parent"]["predictions"]
        assert (own["x"], own["y"]) == (20.0, 20.0)
        assert (parent["x"], parent["y"]) == (20.0 + origin[0], 20.0 + origin[1])
        for row in (own, parent):
            assert (row["width"], row["height"]) == (20.0, 16.0)
            assert row["class"] == "union"
            assert row["confidence"] == pytest.approx(0.85)
        assert own["parent_id"] == "crop"
        assert parent["parent_id"] == "image"
