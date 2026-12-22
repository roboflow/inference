"""Run the static crop in V2_MIGRATION.md through both execution engines."""

from copy import deepcopy

import numpy as np
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.engine import compile_workflow


def test_static_crop_preserves_pixels_and_batch_order() -> None:
    legacy = {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": [
            {
                "type": "roboflow_core/absolute_static_crop@v1",
                "name": "crop",
                "images": "$inputs.image",
                "x_center": 3,
                "y_center": 3,
                "width": 4,
                "height": 4,
            }
        ],
        "outputs": [
            {"type": "JsonField", "name": "crop", "selector": "$steps.crop.crops"}
        ],
    }
    migrated = deepcopy(legacy)
    migrated["version"] = "2.0"
    step = migrated["steps"][0]
    step["image"] = step.pop("images")
    first = np.arange(6 * 6 * 3, dtype=np.uint8).reshape(6, 6, 3)
    frames = [first, 255 - first]

    engine = ExecutionEngine.init(workflow_definition=legacy)
    old_rows = engine.run(runtime_parameters={"image": frames})
    plan = compile_workflow(migrated, catalogue=create_catalogue())
    images = [ImageData.from_numpy_rgb(frame[:, :, ::-1].copy()) for frame in frames]
    with plan.create_session() as session:
        new_rows = session.run({"image": images}).rows()

    for frame, old, new in zip(frames, old_rows, new_rows, strict=True):
        expected = frame[1:5, 1:5]
        actual_rgb = new["crop"].tensor_image.cpu().permute(1, 2, 0).numpy()
        np.testing.assert_array_equal(old["crop"].numpy_image, expected)
        np.testing.assert_array_equal(actual_rgb[:, :, ::-1], expected)
