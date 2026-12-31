"""One workflow through all block versions that accept oriented detections.

Oriented Object Detection Model (fixed outputs) -> Detections Filter -> the ten
new versions, compiled and run by the Execution Engine in the active data
representation. The model manager and the Stability AI API are replaced at the
seams other workflow tests use.
"""

from copy import deepcopy
from typing import Any
from unittest import mock

import cv2
import numpy as np
import pytest
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.transformations.detections_filter.v1 import (
    OPERATIONS_EXAMPLE,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine

from .oriented_inputs import (
    HEIGHT,
    INSIDE,
    OUTSIDE_IN_BOUNDS,
    SECOND,
    TILTED,
    WIDTH,
    at,
    block_module,
    changed,
    noise,
    oriented_payload,
)

GENERATED = np.full((HEIGHT, WIDTH, 3), 77, dtype=np.uint8)
STEPS = {
    "boxes": {"type": "roboflow_core/bounding_box_visualization@v2"},
    "fill": {"type": "roboflow_core/color_visualization@v2", "opacity": 1.0},
    "corners": {"type": "roboflow_core/corner_visualization@v2"},
    "blur": {"type": "roboflow_core/blur_visualization@v2"},
    "pixelate": {"type": "roboflow_core/pixelate_visualization@v2"},
    "background": {
        "type": "roboflow_core/background_color_visualization@v2",
        "opacity": 1.0,
    },
    "labels": {"type": "roboflow_core/label_visualization@v3", "text": "Dimensions"},
    "rich_labels": {
        "type": "roboflow_core/rich_label_visualization@v2",
        "text": "Area",
    },
}


class FixedModel:
    """A model manager that answers with fixed oriented detections."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def add_model(self, **_: Any) -> None:
        pass

    def run_oriented_object_detection(self, **_: Any) -> list:
        return [deepcopy(self._payload)]


def _definition() -> dict:
    # Keep the detections of class "forklift": the tilted box.
    operations = deepcopy(OPERATIONS_EXAMPLE)
    operations[0]["filter_operation"]["statements"][0]["right_operand"] = {
        "type": "StaticOperand",
        "value": ["forklift"],
    }
    steps = [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "detect",
            "images": "$inputs.image",
            "model_id": "forklifts/1",
        },
        {
            "type": "roboflow_core/detections_filter@v1",
            "name": "forklifts",
            "predictions": "$steps.detect.predictions",
            "operations": operations,
        },
        {
            "type": "roboflow_core/model_comparison_visualization@v2",
            "name": "comparison",
            "image": "$inputs.image",
            "predictions_a": "$steps.detect.predictions",
            "predictions_b": "$steps.forklifts.predictions",
            "opacity": 1.0,
        },
        {
            "type": "roboflow_core/stability_ai_inpainting@v2",
            "name": "inpaint",
            "image": "$inputs.image",
            "segmentation_mask": "$steps.forklifts.predictions",
            "prompt": "a pallet",
            "api_key": "key",
        },
    ]
    for name, step in STEPS.items():
        steps.append(
            dict(
                step,
                name=name,
                image="$inputs.image",
                predictions="$steps.forklifts.predictions",
            )
        )
    names = [step["name"] for step in steps[2:]]
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"}],
        "steps": steps,
        "outputs": [
            {"type": "JsonField", "name": name, "selector": f"$steps.{name}.image"}
            for name in names
        ]
        + [
            {
                "type": "JsonField",
                "name": "forklifts",
                "selector": "$steps.forklifts.predictions",
            },
            # The input image, serialized the way the step outputs are.
            {"type": "JsonField", "name": "unannotated", "selector": "$inputs.image"},
        ],
    }


@pytest.fixture
def outputs(bundled_fonts: None) -> dict:
    reply = mock.MagicMock(status_code=200)
    reply.content = cv2.imencode(".png", GENERATED)[1].tobytes()
    inpainting = block_module("models.foundation.stability_ai.inpainting.v2")
    engine = ExecutionEngine.init(
        workflow_definition=_definition(),
        init_parameters={
            "workflows_core.model_manager": FixedModel(
                oriented_payload(TILTED, SECOND)
            ),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
    )
    try:
        with mock.patch.object(inpainting.requests, "post", return_value=reply) as post:
            [result] = engine.run(
                runtime_parameters={"image": noise()}, serialize_results=True
            )
    finally:
        engine.close()
    result["mask sent to the API"] = cv2.imdecode(
        np.frombuffer(post.call_args.kwargs["files"]["mask"], np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )
    return result


def _pixels(serialized: dict) -> np.ndarray:
    """Decode a serialized workflow image."""
    import base64

    return cv2.imdecode(
        np.frombuffer(base64.b64decode(serialized["value"]), np.uint8),
        cv2.IMREAD_COLOR,
    )


def test_the_filter_passes_the_tilted_box_on_as_oriented_detections(
    outputs: dict,
) -> None:
    forklifts = outputs["forklifts"]

    assert forklifts["task_type"] == "oriented-object-detection"
    assert [row["class"] for row in forklifts["predictions"]] == ["forklift"]
    assert forklifts["predictions"][0]["obb"][:4] == pytest.approx(
        [200.0, 150.0, 120.0, 40.0]
    )


@pytest.mark.parametrize("name", sorted(STEPS) + ["comparison"])
def test_every_new_version_draws_in_the_workflow(outputs: dict, name: str) -> None:
    pixels = _pixels(outputs[name])
    unannotated = _pixels(outputs["unannotated"])

    assert pixels.shape == (HEIGHT, WIDTH, 3)
    # Serialized images are JPEGs, and JPEG moves a pixel of noise by more than
    # the margin: compare with the input image serialized the same way.
    assert (np.abs(pixels.astype(int) - unannotated.astype(int)) > 60).any()


def test_region_blocks_work_on_the_rotated_box_in_the_workflow(
    outputs: dict,
) -> None:
    # Both images went through the same JPEG compression: a pixel the block
    # leaves alone differs by far less than 128, summed over the channels.
    unannotated = _pixels(outputs["unannotated"]).astype(int)

    def far(name: str) -> np.ndarray:
        difference = np.abs(_pixels(outputs[name]).astype(int) - unannotated)
        return difference.sum(axis=2) > 128

    # Background Color keeps the box and blackens the rest of its bounds.
    assert at(far("background"), INSIDE) == [False] * len(INSIDE)
    assert at(far("background"), OUTSIDE_IN_BOUNDS) == [True] * len(OUTSIDE_IN_BOUNDS)
    # Model Comparison: model A (both boxes) and model B (the tilted box) agree
    # on the tilted box, so it stays; its bounds are background.
    assert at(far("comparison"), INSIDE) == [False] * len(INSIDE)
    assert at(far("comparison"), OUTSIDE_IN_BOUNDS) == [True] * len(OUTSIDE_IN_BOUNDS)
    # Stability AI Inpainting sent the rotated box as the mask.
    sent = outputs["mask sent to the API"]
    assert all(value > 240 for value in at(sent, INSIDE))
    assert all(value < 15 for value in at(sent, OUTSIDE_IN_BOUNDS))
    assert not changed(_pixels(outputs["inpaint"]), GENERATED).any()
