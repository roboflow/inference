"""Unit tests for Segment Anything 3 3D block including remote execution."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.models.foundation.segment_anything3_3d.v1 import (
    BlockManifest,
    SegmentAnything3_3D_ObjectsBlockV1,
)
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)


@pytest.fixture
def mock_model_manager():
    mock = MagicMock()
    mock_response = MagicMock()
    mock_response.mesh_glb = b"mock_mesh_data"
    mock_response.gaussian_ply = b"mock_gaussian_data"
    mock_response.time = 1.5
    mock_obj = MagicMock()
    mock_obj.mesh_glb = b"obj_mesh"
    mock_obj.gaussian_ply = b"obj_gaussian"
    mock_obj.metadata.rotation = [0, 0, 0, 1]
    mock_obj.metadata.translation = [0, 0, 0]
    mock_obj.metadata.scale = [1, 1, 1]
    mock_response.objects = [mock_obj]
    mock.run_sam3_3d_objects.return_value = mock_response
    return mock


@pytest.fixture
def mock_workflow_image_data():
    start_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    return WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="some"),
        numpy_image=start_image,
    )


@pytest.fixture
def mock_mask_input():
    # Polygon format mask
    return [[10, 10, 100, 10, 100, 100, 10, 100]]


def test_manifest_parsing_valid():
    data = {
        "type": "roboflow_core/segment_anything3_3d_objects@v1",
        "name": "my_sam3_3d_step",
        "images": "$inputs.image",
        "mask_input": "$steps.sam2.predictions",
    }
    result = BlockManifest.model_validate(data)
    assert result.type == "roboflow_core/segment_anything3_3d_objects@v1"


def test_run_locally(mock_model_manager, mock_workflow_image_data, mock_mask_input):
    block = SegmentAnything3_3D_ObjectsBlockV1(
        model_manager=mock_model_manager,
        api_key="test_api_key",
        step_execution_mode=StepExecutionMode.LOCAL,
    )

    result = block.run(
        images=[mock_workflow_image_data],
        mask_input=[mock_mask_input],
    )

    assert len(result) == 1
    assert "mesh_glb" in result[0]
    assert "gaussian_ply" in result[0]
    assert "objects" in result[0]
    assert "inference_time" in result[0]
    mock_model_manager.add_model.assert_called_once()
    mock_model_manager.run_sam3_3d_objects.assert_called_once()


@patch(
    "roboflow_workflows.core_steps.models.foundation.segment_anything3_3d.v1.InferenceHTTPClient"
)
def test_run_remotely_calls_sam3_3d_infer(
    mock_client_cls, mock_model_manager, mock_workflow_image_data, mock_mask_input
):
    """Test that remote execution uses the sam3_3d_infer client method."""
    mock_client = MagicMock()
    mock_client.sam3_3d_infer.return_value = {
        "mesh_glb": "base64_mesh_data",
        "gaussian_ply": "base64_gaussian_data",
        "objects": [
            {
                "mesh_glb": "obj_mesh_b64",
                "gaussian_ply": "obj_gaussian_b64",
                "metadata": {
                    "rotation": [0, 0, 0, 1],
                    "translation": [0, 0, 0],
                    "scale": [1, 1, 1],
                },
            }
        ],
        "time": 1.5,
    }
    mock_client_cls.return_value = mock_client

    block = SegmentAnything3_3D_ObjectsBlockV1(
        model_manager=mock_model_manager,
        api_key="test_api_key",
        step_execution_mode=StepExecutionMode.REMOTE,
    )

    result = block.run(
        images=[mock_workflow_image_data],
        mask_input=[mock_mask_input],
    )

    assert len(result) == 1
    assert "mesh_glb" in result[0]
    assert "gaussian_ply" in result[0]
    assert "objects" in result[0]
    assert "inference_time" in result[0]
    mock_client.sam3_3d_infer.assert_called_once()


@pytest.mark.parametrize("tensor_native", [False, True])
def test_remote_masks_round_trip_as_coco_rle(
    tensor_native, mock_model_manager, mock_workflow_image_data
):
    import json

    import supervision as sv
    import torch
    from pycocotools import mask as mask_utils
    from roboflow_workflows.core_steps.models.foundation.segment_anything3_3d import (
        v1,
        v1_tensor,
    )

    from inference_models.models.base.instance_segmentation import InstanceDetections

    mock_client = MagicMock()
    mock_client.sam3_3d_infer.return_value = {
        "mesh_glb": "base64_mesh_data",
        "gaussian_ply": "base64_gaussian_data",
        "objects": [],
        "time": 1.0,
    }

    masks = np.zeros((2, 480, 640), dtype=bool)
    masks[0, 10:50, 20:60] = True
    masks[0, 15:25, 30:40] = False
    masks[1, 25:40, 70:80] = True
    xyxy = np.array([[20, 10, 60, 50], [70, 25, 80, 40]], dtype=np.float32)
    if tensor_native:
        module = v1_tensor
        detections = InstanceDetections(
            xyxy=torch.from_numpy(xyxy),
            class_id=torch.zeros(2, dtype=torch.int64),
            confidence=torch.ones(2),
            mask=torch.from_numpy(masks),
        )
    else:
        module = v1
        detections = sv.Detections(xyxy=xyxy, mask=masks)

    block = module.SegmentAnything3_3D_ObjectsBlockV1(
        model_manager=mock_model_manager,
        api_key="test_api_key",
        step_execution_mode=StepExecutionMode.REMOTE,
    )
    with patch.object(module, "InferenceHTTPClient", return_value=mock_client):
        result = block.run(images=[mock_workflow_image_data], mask_input=[detections])

    assert len(result) == 1
    mock_client.sam3_3d_infer.assert_called_once()
    sent = mock_client.sam3_3d_infer.call_args.kwargs["mask_input"]
    decoded = mask_utils.decode(json.loads(json.dumps(sent)))
    np.testing.assert_array_equal(decoded.transpose(2, 0, 1), masks)


def test_sam3_3d_registers_the_model_once_before_inferring(
    mock_workflow_image_data, mock_mask_input
) -> None:
    """Round-2 defect 3: inference needs an already-loaded model
    (`managers/base.py:639` raises otherwise), so the block keeps its single
    pre-loop registration and the adapter never registers for this family."""
    from unittest.mock import MagicMock

    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.core_steps.models.foundation.segment_anything3_3d.v1 import (
        SegmentAnything3_3D_ObjectsBlockV1,
    )

    calls = []
    response = MagicMock()
    response.mesh_glb = b"mesh"
    response.gaussian_ply = b"gaussian"
    response.time = 1.5
    obj = MagicMock()
    obj.mesh_glb = b"obj_mesh"
    obj.gaussian_ply = b"obj_gaussian"
    obj.metadata.rotation = [0, 0, 0, 1]
    obj.metadata.translation = [0, 0, 0]
    obj.metadata.scale = [1, 1, 1]
    response.objects = [obj]

    model_manager = MagicMock()
    model_manager.add_model.side_effect = lambda **kwargs: calls.append(
        ("add_model", kwargs)
    )

    def _run(**kwargs):
        calls.append(("infer", kwargs))
        return response

    model_manager.run_sam3_3d_objects.side_effect = _run

    block = SegmentAnything3_3D_ObjectsBlockV1(
        model_manager=model_manager,
        api_key="k",
        step_execution_mode=StepExecutionMode.LOCAL,
    )
    results = block.run_locally(
        images=[mock_workflow_image_data, mock_workflow_image_data],
        mask_input=[mock_mask_input, mock_mask_input],
    )

    # One registration, before the loop; then one inference per image.
    assert [name for name, _ in calls] == ["add_model", "infer", "infer"]
    assert calls[0][1] == {"model_id": "sam3-3d-objects", "api_key": "k"}
    assert len(results) == 2
