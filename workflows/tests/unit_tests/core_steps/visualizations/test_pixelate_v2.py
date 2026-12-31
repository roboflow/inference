"""Pixelate Visualization v2: oriented detections are pixelated inside the rotated box.

Runs in both data representations (see ``oriented_inputs``).
"""

from dataclasses import replace
from typing import Any, Union

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.common.oriented import (
    native_corners,
    native_obb_to_sv,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
)

from .oriented_inputs import (
    ALL_KINDS,
    INSIDE,
    OUTSIDE_IN_BOUNDS,
    QUADRILATERAL_FOOTPRINT,
    TILTED,
    TILTED_FOOTPRINT,
    UPRIGHT_KINDS,
    UntouchedInput,
    assert_image_output,
    assert_siblings_declare_the_same_block,
    at,
    block_module,
    changed,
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

PREVIOUS = "visualizations.pixelate.v1"
CURRENT = "visualizations.pixelate.v2"
TYPE = "roboflow_core/pixelate_visualization@v2"
# Upright bounds of the tilted box, computed by hand (see ``oriented_inputs``).
TILTED_BOUNDS = np.array([[138.038, 102.679, 261.962, 197.321]])
# A level 120 x 40 box that moved 25 px to the right: its corners span x 165-285.
MOVED = (225.0, 150.0, 120.0, 40.0, 0.0) + TILTED[5:]
MOVED_BOUNDS = np.array([[165.0, 130.0, 285.0, 170.0]])


def _draw(
    predictions: Union[sv.Detections, TensorNativePrediction],
    pixels: np.ndarray,
    **parameters: Any,
) -> np.ndarray:
    result = run_block(
        make_block(block_module(CURRENT)),
        image=workflow_image(pixels),
        predictions=predictions,
        copy_image=True,
        **parameters,
    )
    return pixels_of(result)


def _pixelated_bounds(pixel_size: int) -> np.ndarray:
    """Pixelate the upright bounds of the tilted box, as version 1 does."""
    return sv.PixelateAnnotator(pixel_size=pixel_size).annotate(
        noise(), sv.Detections(xyxy=TILTED_BOUNDS)
    )


@pytest.mark.parametrize("kind", UPRIGHT_KINDS)
@pytest.mark.parametrize("parameters", [{}, {"pixel_size": 7}])
@pytest.mark.parametrize("copy_image", [True, False])
def test_pixelate_v2_matches_v1_for_upright_input(
    kind: str, parameters: dict, copy_image: bool
) -> None:
    outputs = []
    for path in (PREVIOUS, CURRENT):
        image = workflow_image(noise())
        result = run_block(
            make_block(block_module(path)),
            image=image,
            predictions=upright(kind),
            copy_image=copy_image,
            **parameters,
        )
        outputs.append((pixels_of(result), image.numpy_image))

    (previous, previous_input), (current, current_input) = outputs
    assert np.array_equal(current, previous)
    assert np.array_equal(current_input, previous_input)
    if kind != "empty":
        assert not np.array_equal(current, noise())


@pytest.mark.parametrize("pixel_size", [20, 8])
def test_pixelate_v2_pixelates_the_tilted_box_and_not_its_bounds(
    pixel_size: int,
) -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)
    reference = _pixelated_bounds(pixel_size)

    output = _draw(predictions, noise(), pixel_size=pixel_size)

    # Inside the box: the mosaic of the bounds. Outside: the original pixels,
    # also where version 1 would have put the mosaic.
    assert at(output, INSIDE) == at(reference, INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == at(noise(), OUTSIDE_IN_BOUNDS)
    assert at(changed(reference, noise()), OUTSIDE_IN_BOUNDS) == [True] * 4
    difference = changed(output, noise())
    low, high = TILTED_FOOTPRINT
    assert 0.97 * low <= difference.sum() <= high
    # Every changed pixel carries the mosaic value.
    assert np.array_equal(output[difference], reference[difference])
    untouched.check()


def _with_bounds_left_behind(
    predictions: Union[sv.Detections, TensorNativeDetections], pixels: float = 25.0
) -> Union[sv.Detections, TensorNativeDetections]:
    """Move the upright bounds left and keep the corners.

    Stabilize Detections v2 leaves oriented detections like this: it smooths
    ``xyxy`` and does not move the corners.
    """
    if isinstance(predictions, sv.Detections):
        predictions.xyxy = predictions.xyxy - np.array(
            [pixels, 0, pixels, 0], dtype=predictions.xyxy.dtype
        )
        return predictions
    import torch

    shift = torch.tensor([pixels, 0, pixels, 0], dtype=predictions.xyxy.dtype)
    return replace(predictions, xyxy=predictions.xyxy - shift)


@pytest.mark.parametrize("row", [MOVED, TILTED])
def test_pixelate_v2_covers_the_box_when_its_bounds_lag_behind_the_corners(
    row: tuple,
) -> None:
    predictions = _with_bounds_left_behind(oriented(row))
    bounds, corners = predictions.xyxy.tolist(), native_corners(predictions)

    output = _draw(predictions, noise())

    # The same picture as for the box with matching bounds.
    assert np.array_equal(output, _draw(oriented(row), noise()))
    # The input keeps its bounds and its corners.
    assert predictions.xyxy.tolist() == bounds
    assert np.array_equal(native_corners(predictions), corners)


def test_pixelate_v2_covers_both_ends_of_a_box_whose_bounds_lag_behind() -> None:
    reference = sv.PixelateAnnotator(pixel_size=20).annotate(
        noise(), sv.Detections(xyxy=MOVED_BOUNDS)
    )

    output = _draw(_with_bounds_left_behind(oriented(MOVED)), noise())

    difference = changed(output, noise())
    # Well inside the right end and the left end of the box: all pixelated.
    assert difference[132:168, 262:283].all()
    assert difference[132:168, 167:190].all()
    # Left of the box, inside the bounds that lag behind: the original pixels.
    assert not difference[:, :164].any()
    assert np.array_equal(output[difference], reference[difference])


@pytest.mark.parametrize("copy_image", [True, False])
def test_pixelate_v2_returns_the_image_for_an_empty_oriented_prediction(
    copy_image: bool,
) -> None:
    predictions = empty_oriented()
    untouched = UntouchedInput(predictions)
    image = workflow_image(noise())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=predictions,
        copy_image=copy_image,
    )

    assert np.array_equal(pixels_of(result), noise())
    untouched.check()


def test_pixelate_v2_pixelates_the_input_image_without_a_copy() -> None:
    image = workflow_image(noise())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=False,
    )

    difference = changed(pixels_of(result), noise())
    assert at(difference, INSIDE) == [True] * len(INSIDE)
    assert at(difference, OUTSIDE_IN_BOUNDS) == [False] * len(OUTSIDE_IN_BOUNDS)
    assert np.array_equal(image.numpy_image, pixels_of(result))


def test_pixelate_v2_covers_overlapping_oriented_boxes_once() -> None:
    # Two boxes that cross each other around (200, 150).
    crossing = (200.0, 150.0, 120.0, 40.0, -30.0, 0.8, 1, False, "pallet-1", "pallet")

    difference = changed(_draw(oriented(TILTED, crossing), noise()), noise())

    # (150, 165) is inside the second box only: the first box mirrored.
    assert at(difference, INSIDE + [(150, 165), (250, 135)]) == [True] * 5
    # (200, 105) is inside both upright bounds and outside both boxes.
    assert at(difference, [(200, 105), (200, 195)]) == [False, False]


def test_pixelate_v2_pixelates_a_quadrilateral() -> None:
    predictions = quadrilateral()
    untouched = UntouchedInput(predictions)

    difference = changed(_draw(predictions, noise()), noise())

    # (215, 110) is inside the upright bounds but right of the slanted side.
    assert at(difference, [(150, 125), (205, 140), (215, 110)]) == [True, True, False]
    low, high = QUADRILATERAL_FOOTPRINT
    assert 0.97 * low <= difference.sum() <= high
    untouched.check()


def test_pixelate_v2_runs_in_a_workflow_with_oriented_detections() -> None:
    output = run_workflow(
        step={
            "type": TYPE,
            "image": "$inputs.image",
            "predictions": "$inputs.predictions",
            "pixel_size": 20,
        },
        predictions_inputs={"predictions": oriented_payload(TILTED)},
        pixels=noise(),
    )

    assert at(output, INSIDE) == at(_pixelated_bounds(20), INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == at(noise(), OUTSIDE_IN_BOUNDS)


def test_pixelate_v2_covers_the_box_in_a_workflow_when_its_bounds_lag_behind() -> None:
    step = {
        "type": TYPE,
        "image": "$inputs.image",
        "predictions": "$inputs.predictions",
    }
    # The detections enter the workflow as a carrier, with the bounds 25 px
    # left of the corners.
    lagging = native_obb_to_sv(_with_bounds_left_behind(oriented(MOVED)))

    output = run_workflow(
        step=step, predictions_inputs={"predictions": lagging}, pixels=noise()
    )

    expected = run_workflow(
        step=step,
        predictions_inputs={"predictions": oriented_payload(MOVED)},
        pixels=noise(),
    )
    assert np.array_equal(output, expected)
    difference = changed(output, noise())
    assert difference[132:168, 262:283].all()
    assert not difference[:, :164].any()


def test_pixelate_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "pixelate",
            "images": "$inputs.image",
            "predictions": "$steps.model.predictions",
        }
    )

    assert parsed.type == TYPE and parsed.pixel_size == 20
    assert input_kinds(manifest) == ALL_KINDS
    assert_image_output(manifest)
    assert manifest.model_json_schema()["version"] == "v2"
    # The alias of version 1 stays with version 1.
    with pytest.raises(ValueError):
        manifest.model_validate(
            {
                "type": "PixelateVisualization",
                "name": "pixelate",
                "images": "$inputs.image",
                "predictions": "$steps.model.predictions",
            }
        )


def test_pixelate_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT)
