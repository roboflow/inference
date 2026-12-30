import cv2
import numpy as np
import pytest
import supervision as sv
import torch
from roboflow_workflows.environment import ENABLE_TENSOR_DATA_REPRESENTATION
from roboflow_workflows.execution_engine.core import ExecutionEngine

from inference_models.models.base.instance_segmentation import InstanceDetections
from tests.workflows.integration_tests.execution.tensor_input_utils import (
    numpy_image_as_tensor,
)


def test_workflow_measures_washer_area_after_mask_edge_snap_v2() -> None:
    """Snap a washer mask and measure its area without the hole."""
    workflow = {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "segmentation"},
        ],
        "steps": [
            {
                "type": "roboflow_core/mask_edge_snap@v2",
                "name": "snap",
                "image": "$inputs.image",
                "segmentation": "$inputs.segmentation",
            },
            {
                "type": "roboflow_core/mask_area_measurement@v1",
                "name": "area",
                "predictions": "$steps.snap.refined_segmentation",
            },
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "predictions",
                "selector": "$steps.area.predictions",
            }
        ],
    }
    washer = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(washer, center=(150, 150), radius=120, color=1, thickness=-1)
    cv2.circle(washer, center=(150, 150), radius=60, color=0, thickness=-1)
    image = np.where(washer[..., None], 170, 60).astype(np.uint8).repeat(3, axis=2)
    masks = washer[None] > 0
    xyxy = sv.mask_to_xyxy(masks=masks)
    if ENABLE_TENSOR_DATA_REPRESENTATION:
        image = numpy_image_as_tensor(image)
        segmentation = InstanceDetections(
            xyxy=torch.from_numpy(xyxy),
            class_id=torch.zeros(1, dtype=torch.long),
            confidence=torch.ones(1),
            mask=torch.from_numpy(masks),
        )
    else:
        segmentation = sv.Detections(
            xyxy=xyxy,
            mask=masks,
            confidence=np.ones(1),
            class_id=np.zeros(1, dtype=int),
        )
    execution_engine = ExecutionEngine.init(
        workflow_definition=workflow,
        init_parameters={},
    )

    try:
        result = execution_engine.run(
            runtime_parameters={"image": image, "segmentation": segmentation}
        )
    finally:
        execution_engine.close()

    predictions = result[0]["predictions"]
    area = (
        predictions.bboxes_metadata[0]["area_px"]
        if ENABLE_TENSOR_DATA_REPRESENTATION
        else predictions.data["area_px"][0]
    )
    assert area == pytest.approx(washer.sum(), rel=0.03)
