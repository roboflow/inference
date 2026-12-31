"""Stability AI Inpainting v2: oriented detections mark the area to inpaint.

Runs in both data representations. The Stability AI API is never called:
``requests.post``, the block's only way out, is replaced.
"""

from typing import Any, Tuple, Union
from unittest import mock

import cv2
import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.common.tensor_native import TensorNativePrediction
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.types import IMAGE_KIND

from tests.unit_tests.core_steps.visualizations.oriented_inputs import (
    HEIGHT,
    INSIDE,
    OUTSIDE_IN_BOUNDS,
    QUADRILATERAL_FOOTPRINT,
    TILTED,
    TILTED_FOOTPRINT,
    WIDTH,
    UntouchedInput,
    assert_siblings_declare_the_same_block,
    at,
    block_module,
    empty_oriented,
    input_kinds,
    make_block,
    noise,
    oriented,
    oriented_payload,
    quadrilateral,
    run_block,
    run_workflow,
    upright,
    workflow_image,
)

PREVIOUS = "models.foundation.stability_ai.inpainting.v1"
CURRENT = "models.foundation.stability_ai.inpainting.v2"
TYPE = "roboflow_core/stability_ai_inpainting@v2"
# What the API "returns": an image no input holds.
GENERATED = np.full((HEIGHT, WIDTH, 3), 77, dtype=np.uint8)


def _reply() -> mock.MagicMock:
    reply = mock.MagicMock(status_code=200)
    reply.content = cv2.imencode(".png", GENERATED)[1].tobytes()
    return reply


def _inpaint(
    path: str,
    segmentation_mask: Union[sv.Detections, TensorNativePrediction],
    **parameters: Any,
) -> Tuple[dict, Any]:
    """Run a version of the block; return ``(result, request)``."""
    module = block_module(path)
    if "preset" in parameters:
        # Each version has its own enumeration of presets.
        parameters["preset"] = module.StabilityAIPresets[parameters["preset"]]
    with mock.patch.object(module.requests, "post", return_value=_reply()) as post:
        result = run_block(
            make_block(module),
            image=workflow_image(noise()),
            segmentation_mask=segmentation_mask,
            prompt="a pallet",
            negative_prompt=None,
            api_key="key",
            **parameters,
        )
    assert post.call_count == 1
    return result, post.call_args


def _sent_mask(request: Any) -> np.ndarray:
    """Decode the mask the block sent: white marks the area to inpaint."""
    return cv2.imdecode(
        np.frombuffer(request.kwargs["files"]["mask"], np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"invert_segmentation_mask": True},
        {"seed": 200, "preset": "ANIME"},
    ],
)
def test_inpainting_v2_matches_v1_for_segmentation_masks(parameters: dict) -> None:
    previous, previous_request = _inpaint(
        PREVIOUS, upright("instance_segmentation"), **parameters
    )
    current, current_request = _inpaint(
        CURRENT, upright("instance_segmentation"), **parameters
    )

    assert current_request.args == previous_request.args
    assert current_request.kwargs == previous_request.kwargs
    assert np.array_equal(current["image"].numpy_image, previous["image"].numpy_image)
    assert set(current) == set(previous) == {"image"}
    assert _sent_mask(current_request).any()


def test_inpainting_v2_sends_the_tilted_box_as_the_mask() -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)

    result, request = _inpaint(CURRENT, predictions)

    sent = _sent_mask(request)
    assert sent.shape == (HEIGHT, WIDTH)
    # White inside the box; black in the rest of its upright bounds. The block
    # blurs the mask with a 15 px kernel, so the points keep 8 px from the edge.
    assert all(value > 240 for value in at(sent, INSIDE))
    assert all(value < 15 for value in at(sent, OUTSIDE_IN_BOUNDS))
    low, high = TILTED_FOOTPRINT
    assert 0.95 * low <= (sent > 127).sum() <= 1.05 * high
    assert np.array_equal(result["image"].numpy_image, GENERATED)
    untouched.check()


def test_inpainting_v2_inverts_the_mask_of_the_tilted_box() -> None:
    _, request = _inpaint(CURRENT, oriented(), invert_segmentation_mask=True)

    sent = _sent_mask(request)
    assert all(value < 15 for value in at(sent, INSIDE))
    assert all(value > 240 for value in at(sent, OUTSIDE_IN_BOUNDS))


def test_inpainting_v2_sends_an_empty_mask_for_an_empty_oriented_prediction() -> None:
    predictions = empty_oriented()
    untouched = UntouchedInput(predictions)

    result, request = _inpaint(CURRENT, predictions)

    assert not _sent_mask(request).any()
    assert np.array_equal(result["image"].numpy_image, GENERATED)
    untouched.check()


def test_inpainting_v2_sends_a_quadrilateral_as_the_mask() -> None:
    predictions = quadrilateral()
    untouched = UntouchedInput(predictions)

    _, request = _inpaint(CURRENT, predictions)

    sent = _sent_mask(request)
    # Corners (100, 100), (200, 100), (220, 150), (100, 150). (217, 106) is
    # inside the upright bounds, 13 px right of the slanted side.
    assert all(value > 240 for value in at(sent, [(150, 125), (200, 135)]))
    assert all(value < 15 for value in at(sent, [(217, 106)]))
    low, high = QUADRILATERAL_FOOTPRINT
    assert 0.95 * low <= (sent > 127).sum() <= 1.05 * high
    untouched.check()


def test_inpainting_v2_runs_in_a_workflow_with_oriented_detections() -> None:
    module = block_module(CURRENT)
    with mock.patch.object(module.requests, "post", return_value=_reply()) as post:
        output = run_workflow(
            step={
                "type": TYPE,
                "image": "$inputs.image",
                "segmentation_mask": "$inputs.predictions",
                "prompt": "a pallet",
                "api_key": "key",
            },
            predictions_inputs={"predictions": oriented_payload(TILTED)},
            pixels=noise(),
        )

    assert post.call_count == 1
    sent = _sent_mask(post.call_args)
    assert all(value > 240 for value in at(sent, INSIDE))
    assert all(value < 15 for value in at(sent, OUTSIDE_IN_BOUNDS))
    assert np.array_equal(output, GENERATED)


def test_inpainting_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "inpaint",
            "image": "$inputs.image",
            "segmentation_mask": "$steps.model.predictions",
            "prompt": "a pallet",
            "api_key": "$inputs.key",
        }
    )

    assert parsed.type == TYPE
    assert parsed.invert_segmentation_mask is False
    assert input_kinds(manifest, "segmentation_mask") == [
        "instance_segmentation_prediction",
        "oriented_object_detection_prediction",
    ]
    assert manifest.describe_outputs() == [
        OutputDefinition(name="image", kind=[IMAGE_KIND])
    ]
    assert manifest.model_json_schema()["version"] == "v2"
    with pytest.raises(ValueError):
        manifest.model_validate(
            {
                "type": "roboflow_core/stability_ai_inpainting@v1",
                "name": "inpaint",
                "image": "$inputs.image",
                "segmentation_mask": "$steps.model.predictions",
                "prompt": "a pallet",
                "api_key": "$inputs.key",
            }
        )


def test_inpainting_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT, field="segmentation_mask")
