"""Model Comparison Visualization v2: oriented detections are compared by their rotated boxes.

Runs in both data representations (see ``oriented_inputs``).
"""

from typing import Any, Union

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
)

from .oriented_inputs import (
    INSIDE,
    OUTSIDE_IN_BOUNDS,
    TENSOR,
    TILTED,
    UPRIGHT_KINDS,
    UntouchedInput,
    assert_image_output,
    assert_siblings_declare_the_same_block,
    at,
    block_module,
    empty_oriented,
    input_kinds,
    make_block,
    noise,
    oriented,
    oriented_payload,
    pixels_of,
    quadrilateral,
    run_block,
    run_workflow,
    upright,
    workflow_image,
)

PREVIOUS = "visualizations.model_comparison.v1"
CURRENT = "visualizations.model_comparison.v2"
TYPE = "roboflow_core/model_comparison_visualization@v2"
GREEN_BGR, RED_BGR, BLACK_BGR = [0, 255, 0], [0, 0, 255], [0, 0, 0]
# The order version 1 declares, with the oriented kind added at the end.
COMPARISON_KINDS = [
    "object_detection_prediction",
    "instance_segmentation_prediction",
    "rle_instance_segmentation_prediction",
    "keypoint_detection_prediction",
    "oriented_object_detection_prediction",
]


def _draw(
    predictions_a: Union[sv.Detections, TensorNativePrediction],
    predictions_b: Union[sv.Detections, TensorNativePrediction],
    pixels: np.ndarray,
    **parameters: Any,
) -> np.ndarray:
    result = run_block(
        make_block(block_module(CURRENT)),
        image=workflow_image(pixels),
        predictions_a=predictions_a,
        predictions_b=predictions_b,
        copy_image=True,
        **parameters,
    )
    return pixels_of(result)


def _bounds_of_the_tilted_box() -> Union[sv.Detections, TensorNativeDetections]:
    """An ordinary detection whose box is the upright bounds of the tilted box."""
    detections = sv.Detections(
        xyxy=np.array([[138.0, 102.0, 262.0, 198.0]]),
        class_id=np.array([0]),
        confidence=np.array([0.9]),
        data={"class_name": np.array(["forklift"]), "detection_id": np.array(["a"])},
    )
    if not TENSOR:
        return detections
    from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
        sv_detections_to_native,
    )

    return sv_detections_to_native(detections)


@pytest.mark.parametrize("kind_a", UPRIGHT_KINDS)
@pytest.mark.parametrize("kind_b", ["object_detection", "instance_segmentation"])
@pytest.mark.parametrize(
    "parameters", [{}, {"opacity": 1.0, "color_a": "#0000FF", "color_b": "WHITE"}]
)
@pytest.mark.parametrize("copy_image", [True, False])
def test_model_comparison_v2_matches_v1_for_upright_input(
    kind_a: str, kind_b: str, parameters: dict, copy_image: bool
) -> None:
    outputs = []
    for path in (PREVIOUS, CURRENT):
        image = workflow_image(noise())
        result = run_block(
            make_block(block_module(path)),
            image=image,
            predictions_a=upright(kind_a),
            predictions_b=upright(kind_b, first_row=1),
            copy_image=copy_image,
            **parameters,
        )
        outputs.append((pixels_of(result), image.numpy_image))

    (previous, previous_input), (current, current_input) = outputs
    assert np.array_equal(current, previous)
    assert np.array_equal(current_input, previous_input)
    assert not np.array_equal(current, noise())


def test_model_comparison_v2_colors_the_tilted_box_only_model_a_predicted() -> None:
    predictions_a, predictions_b = oriented(), empty_oriented()
    untouched = [UntouchedInput(predictions_a), UntouchedInput(predictions_b)]

    output = _draw(predictions_a, predictions_b, noise(), opacity=1.0)

    # Model A only: `color_a` (green). Neither model: the background (black),
    # also inside the upright bounds of the box.
    assert at(output, INSIDE) == [GREEN_BGR] * len(INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [BLACK_BGR] * len(OUTSIDE_IN_BOUNDS)
    for check in untouched:
        check.check()


def test_model_comparison_v2_colors_the_tilted_box_only_model_b_predicted() -> None:
    output = _draw(empty_oriented(), oriented(), noise(), opacity=1.0)

    assert at(output, INSIDE) == [RED_BGR] * len(INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [BLACK_BGR] * len(OUTSIDE_IN_BOUNDS)


def test_model_comparison_v2_leaves_a_box_both_models_predicted() -> None:
    output = _draw(oriented(), oriented(), noise(), opacity=1.0)

    assert at(output, INSIDE) == at(noise(), INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [BLACK_BGR] * len(OUTSIDE_IN_BOUNDS)


def test_model_comparison_v2_compares_an_oriented_box_with_an_ordinary_one() -> None:
    # Model A: the tilted box. Model B: an ordinary box over its upright bounds.
    output = _draw(oriented(), _bounds_of_the_tilted_box(), noise(), opacity=1.0)

    # Both models cover the tilted box; only model B covers the rest of the
    # bounds; neither covers the rest of the image.
    assert at(output, INSIDE) == at(noise(), INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [RED_BGR] * len(OUTSIDE_IN_BOUNDS)
    assert at(output, [(20, 20), (380, 280)]) == [BLACK_BGR] * 2


def test_model_comparison_v2_covers_everything_for_empty_oriented_predictions() -> None:
    output = _draw(empty_oriented(), empty_oriented(), noise(), opacity=1.0)

    assert not output.any()


def test_model_comparison_v2_compares_a_quadrilateral() -> None:
    predictions = quadrilateral()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, empty_oriented(), noise(), opacity=1.0)

    # (215, 110) is inside the upright bounds but right of the slanted side.
    assert at(output, [(150, 125), (205, 140), (215, 110)]) == [
        GREEN_BGR,
        GREEN_BGR,
        BLACK_BGR,
    ]
    untouched.check()


def test_model_comparison_v2_runs_in_a_workflow_with_oriented_detections() -> None:
    output = run_workflow(
        step={
            "type": TYPE,
            "image": "$inputs.image",
            "predictions_a": "$inputs.predictions_a",
            "predictions_b": "$inputs.predictions_b",
            "opacity": 1.0,
        },
        predictions_inputs={
            "predictions_a": oriented_payload(TILTED),
            "predictions_b": oriented_payload(),
        },
        pixels=noise(),
    )

    assert at(output, INSIDE) == [GREEN_BGR] * len(INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [BLACK_BGR] * len(OUTSIDE_IN_BOUNDS)


def test_model_comparison_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "comparison",
            "images": "$inputs.image",
            "predictions_a": "$steps.a.predictions",
            "predictions_b": "$steps.b.predictions",
        }
    )

    assert parsed.type == TYPE
    assert (parsed.color_a, parsed.color_b, parsed.opacity) == ("GREEN", "RED", 0.7)
    assert input_kinds(manifest, "predictions_a") == COMPARISON_KINDS
    assert input_kinds(manifest, "predictions_b") == COMPARISON_KINDS
    assert_image_output(manifest)
    assert manifest.model_json_schema()["version"] == "v2"


def test_model_comparison_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT, field="predictions_a")
    assert_siblings_declare_the_same_block(CURRENT, field="predictions_b")
