"""Color Visualization v2: oriented detections are filled along the rotated box.

Runs in both data representations (see ``oriented_inputs``).
"""

from typing import Any, List, Optional, Union

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.common.tensor_native import TensorNativePrediction

from .oriented_inputs import (
    ALL_KINDS,
    HEIGHT,
    INSIDE,
    OUTSIDE_IN_BOUNDS,
    QUADRILATERAL_FOOTPRINT,
    TILTED,
    TILTED_FOOTPRINT,
    UPRIGHT_KINDS,
    WIDTH,
    UntouchedInput,
    assert_image_output,
    assert_siblings_declare_the_same_block,
    at,
    block_module,
    changed,
    count_within,
    empty_oriented,
    grey,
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
    with_tracker_ids,
    workflow_image,
)

PREVIOUS = "visualizations.color.v1"
CURRENT = "visualizations.color.v2"
TYPE = "roboflow_core/color_visualization@v2"
RED = {"color_palette": "CUSTOM", "custom_colors": ["#FF0000", "#00FF00"]}
RED_BGR, GREEN_BGR, GREY_BGR = [0, 0, 255], [0, 255, 0], [100, 100, 100]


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


@pytest.mark.parametrize("kind", UPRIGHT_KINDS)
@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"opacity": 1.0, "color_axis": "INDEX", "color_palette": "ROBOFLOW"},
        {"color_axis": "TRACK", **RED},
    ],
)
@pytest.mark.parametrize("copy_image", [True, False])
def test_color_v2_matches_v1_for_upright_input(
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


def test_color_v2_fills_the_tilted_box_and_not_its_bounds() -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, grey(), opacity=1.0, **RED)

    assert at(output, INSIDE) == [RED_BGR] * len(INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [GREY_BGR] * len(OUTSIDE_IN_BOUNDS)
    assert count_within(changed(output, grey()).sum(), TILTED_FOOTPRINT)
    untouched.check()


def test_color_v2_blends_with_the_given_opacity() -> None:
    output = _draw(oriented(), grey(), opacity=0.5, **RED)

    # Half of red (0, 0, 255) and half of grey (100, 100, 100), in BGR.
    assert np.allclose(at(output, INSIDE), [[50, 50, 177.5]] * len(INSIDE), atol=0.6)
    assert at(output, OUTSIDE_IN_BOUNDS) == [GREY_BGR] * len(OUTSIDE_IN_BOUNDS)


@pytest.mark.parametrize(
    "color_axis, tracker_ids, expected",
    [
        ("CLASS", None, [RED_BGR, GREEN_BGR]),
        ("INDEX", None, [RED_BGR, GREEN_BGR]),
        ("TRACK", [1, 0], [GREEN_BGR, RED_BGR]),
    ],
)
def test_color_v2_colors_each_oriented_box_by_the_color_axis(
    color_axis: str, tracker_ids: Optional[List[int]], expected: list
) -> None:
    # Two boxes: class 0 around (200, 150) and class 1 around (90, 60).
    second = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-1", "pallet")
    predictions = oriented(TILTED, second)
    if tracker_ids is not None:
        predictions = with_tracker_ids(predictions, tracker_ids)

    output = _draw(predictions, grey(), opacity=1.0, color_axis=color_axis, **RED)

    assert at(output, [(200, 150), (90, 60)]) == expected


@pytest.mark.parametrize("copy_image", [True, False])
def test_color_v2_returns_the_image_for_an_empty_oriented_prediction(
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


def test_color_v2_draws_into_the_input_image_without_a_copy() -> None:
    image = workflow_image(grey())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=False,
        opacity=1.0,
        **RED,
    )

    assert at(pixels_of(result), INSIDE) == [RED_BGR] * len(INSIDE)
    assert np.array_equal(image.numpy_image, pixels_of(result))


@pytest.mark.parametrize("copy_image", [True, False])
def test_color_v2_fills_the_tilted_box_on_a_single_channel_image(
    copy_image: bool,
) -> None:
    # A 2-D image, as the Convert Grayscale block returns it.
    single_channel = grey()[:, :, 0]
    image = workflow_image(single_channel)

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=copy_image,
        opacity=1.0,
        **RED,
    )

    output = pixels_of(result)
    assert output.shape == (HEIGHT, WIDTH)
    assert all(value != 100 for value in at(output, INSIDE))
    assert at(output, OUTSIDE_IN_BOUNDS) == [100] * len(OUTSIDE_IN_BOUNDS)
    assert count_within((output != single_channel).sum(), TILTED_FOOTPRINT)
    # Without a copy the block draws into the input image.
    assert np.array_equal(
        image.numpy_image, single_channel if copy_image else output
    )


def test_color_v2_fills_a_quadrilateral() -> None:
    predictions = quadrilateral()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, grey(), opacity=1.0, **RED)

    # Corners (100, 100), (200, 100), (220, 150), (100, 150). (215, 110) is
    # inside the upright bounds but right of the slanted side.
    assert at(output, [(150, 125), (205, 140)]) == [RED_BGR] * 2
    assert at(output, [(215, 110)]) == [GREY_BGR]
    assert count_within(changed(output, grey()).sum(), QUADRILATERAL_FOOTPRINT)
    untouched.check()


def test_color_v2_runs_in_a_workflow_with_oriented_detections() -> None:
    output = run_workflow(
        step={
            "type": TYPE,
            "image": "$inputs.image",
            "predictions": "$inputs.predictions",
            "color_palette": "CUSTOM",
            "custom_colors": ["#FF0000"],
            "opacity": 1.0,
        },
        predictions_inputs={"predictions": oriented_payload(TILTED)},
        pixels=grey(),
    )

    assert at(output, INSIDE) == [RED_BGR] * len(INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [GREY_BGR] * len(OUTSIDE_IN_BOUNDS)


def test_color_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "fill",
            "images": "$inputs.image",
            "predictions": "$steps.model.predictions",
        }
    )

    assert parsed.type == TYPE and parsed.opacity == 0.5
    assert input_kinds(manifest) == ALL_KINDS
    assert_image_output(manifest)
    assert manifest.model_json_schema()["version"] == "v2"
    # The alias of version 1 stays with version 1.
    with pytest.raises(ValueError):
        manifest.model_validate(
            {
                "type": "ColorVisualization",
                "name": "fill",
                "images": "$inputs.image",
                "predictions": "$steps.model.predictions",
            }
        )


def test_color_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT)
