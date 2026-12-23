"""Compile the published visualization example without executing arbitrary Markdown."""

import ast

import torch
from roboflow_workflows.v2.blocks import create_catalogue
from roboflow_workflows.v2.blocks.models.cache import ModelCache
from roboflow_workflows.v2.data.image import ImageData
from roboflow_workflows.v2.engine import CompileOptions, compile_workflow

from tests.v2.support.models.fake_task_models import FakeLoader, NmsDetector
from tests.v2.support.paths import WORKFLOWS_ROOT


def test_detection_visualization_example():
    path = WORKFLOWS_ROOT / "docs" / "v2" / "detection_visualization.md"
    code = (
        path.read_text(encoding="utf-8").split("```python\n", 1)[1].split("```", 1)[0]
    )
    definition = next(
        ast.literal_eval(statement.value)
        for statement in ast.parse(code).body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id == "definition"
    )
    catalogue = create_catalogue()
    plan = compile_workflow(definition, catalogue=catalogue)
    assert plan.outputs[0].name == "annotated"
    fast = compile_workflow(
        definition, catalogue=catalogue, options=CompileOptions(quality="fast")
    )
    assert fast.step(("draw",)).implementation.name == "fast"

    pixels = torch.full((3, 160, 240), 128, dtype=torch.uint8)
    for workflow in (plan, fast):
        image = ImageData.from_tensor(pixels.clone())
        models = ModelCache(FakeLoader(NmsDetector))
        with workflow.create_session({"models": models}) as session:
            (row,) = session.run({"image": [image]}).rows()
        annotated = row["annotated"]
        assert annotated.image_id == image.image_id
        assert not torch.equal(annotated.tensor_image, pixels)
        assert torch.equal(image.tensor_image, pixels)
