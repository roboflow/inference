"""Check the motion contract for both versions through the workflow registry."""

from datetime import datetime, timezone
from typing import TYPE_CHECKING

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    VideoMetadata,
    WorkflowImageData,
)

if TYPE_CHECKING:
    from inference_models.models.base.object_detection import Detections


def _tracked_detections(boxes: list[list[float]]) -> "sv.Detections | Detections":
    xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    class_ids = np.zeros(len(xyxy), dtype=np.int64)
    confidences = np.full(len(xyxy), 0.95, dtype=np.float32)
    metadata = {"image_dimensions": np.array([32, 32])}
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        import torch

        from inference_models.models.base.object_detection import Detections

        return Detections(
            xyxy=torch.from_numpy(xyxy),
            class_id=torch.from_numpy(class_ids),
            confidence=torch.from_numpy(confidences),
            image_metadata=metadata,
            bboxes_metadata=[{"tracker_id": 3, "class_name": "object"} for _ in xyxy],
        )
    return sv.Detections(
        xyxy=xyxy,
        class_id=class_ids,
        confidence=confidences,
        tracker_id=np.full(len(xyxy), 3),
        data={"class_name": np.full(len(xyxy), "object")},
        metadata=metadata,
    )


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize(
    "current_box, expected_v1, expected_v2",
    [
        pytest.param([6, 7, 14, 13], [8, 8, 16, 14], [6, 7, 14, 13], id="resize"),
        pytest.param(
            [9, 9, 14, 13],
            [11, 10, 16, 14],
            [10.5, 10, 15.5, 14],
            id="resize-and-translate",
        ),
        pytest.param(
            [10, 9, 14, 13], [12, 10, 16, 14], [12, 10, 16, 14], id="translate"
        ),
    ],
)
def test_stabilize_detections_motion_contract(
    version: str,
    current_box: list[float],
    expected_v1: list[float],
    expected_v2: list[float],
) -> None:
    """Use the requested motion estimator and keep the track through a gap."""
    definition = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {
                "type": "WorkflowBatchInput",
                "name": "detections",
                "kind": ["object_detection_prediction"],
                "dimensionality": 1,
            },
        ],
        "steps": [
            {
                "type": f"roboflow_core/stabilize_detections@{version}",
                "name": "stabilize",
                "image": "$inputs.image",
                "detections": "$inputs.detections",
                "smoothing_window_size": 3,
                "bbox_smoothing_coefficient": 1.0,
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "detections",
                "coordinates_system": "own",
                "selector": "$steps.stabilize.tracked_detections",
            }
        ],
    }
    engine = ExecutionEngine.init(workflow_definition=definition)
    try:
        compiled = engine._engine._compiled_workflow
        (registered,) = compiled.steps.values()
        block = registered.step
        backend_module = version + (
            "_tensor" if ENABLE_TENSOR_DATA_REPRESENTATION else ""
        )
        assert type(block).__module__.endswith(
            f".stabilize_detections.{backend_module}"
        )

        first_box = [8, 8, 12, 12]
        gap_box = expected_v1 if version == "v1" else expected_v2
        frames = (([first_box], first_box), ([current_box], current_box), ([], gap_box))
        for frame_number, (boxes, expected_box) in enumerate(frames, start=1):
            image = WorkflowImageData(
                parent_metadata=ImageParentMetadata(parent_id="source"),
                numpy_image=np.zeros((32, 32, 3), dtype=np.uint8),
                video_metadata=VideoMetadata(
                    video_identifier="video",
                    frame_number=frame_number,
                    frame_timestamp=datetime.fromtimestamp(
                        frame_number, tz=timezone.utc
                    ),
                    fps=1.0,
                    comes_from_video_file=True,
                ),
            )
            (result,) = engine.run(
                runtime_parameters={
                    "image": image,
                    "detections": [_tracked_detections(boxes)],
                },
                serialize_results=False,
            )
            detections = result["detections"]
            if ENABLE_TENSOR_DATA_REPRESENTATION:
                boxes = detections.xyxy.cpu().numpy()
                assert detections.bboxes_metadata[0]["tracker_id"] == 3
            else:
                boxes = detections.xyxy
                np.testing.assert_array_equal(detections.tracker_id, [3])
            np.testing.assert_allclose(boxes, [expected_box])
    finally:
        engine.close()
