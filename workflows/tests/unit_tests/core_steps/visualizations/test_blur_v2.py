"""Blur Visualization v2: oriented detections are blurred along the rotated box.

Runs in both data representations (see ``oriented_inputs``).
"""

from typing import Any, Union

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

PREVIOUS = "visualizations.blur.v1"
CURRENT = "visualizations.blur.v2"
TYPE = "roboflow_core/blur_visualization@v2"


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


def _two_halves() -> np.ndarray:
    """Black for x < 200 and (200, 200, 200) from x = 200 on."""
    pixels = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    pixels[:, 200:] = 200
    return pixels


@pytest.mark.parametrize("kind", UPRIGHT_KINDS)
@pytest.mark.parametrize("parameters", [{}, {"kernel_size": 5}, {"padding": 6}])
@pytest.mark.parametrize("copy_image", [True, False])
def test_blur_v2_matches_v1_for_upright_input(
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


def test_blur_v2_blurs_the_tilted_box_and_not_its_bounds() -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, noise())

    difference = changed(output, noise())
    assert at(difference, INSIDE) == [True] * len(INSIDE)
    assert at(difference, OUTSIDE_IN_BOUNDS) == [False] * len(OUTSIDE_IN_BOUNDS)
    # Nearly every pixel of noise changes under a blur; none outside the box does.
    low, high = TILTED_FOOTPRINT
    assert 0.97 * low <= difference.sum() <= high
    untouched.check()


def test_blur_v2_averages_the_kernel_window_inside_the_tilted_box() -> None:
    output = _draw(oriented(), _two_halves(), kernel_size=15)

    # (200, 150) is the center of the box. A 15 px window around x = 200 holds
    # 7 black columns (193..199) and 8 columns of 200 (200..207): 8 * 200 / 15.
    assert at(output, [(200, 150)]) == [[107, 107, 107]]
    # (200, 110) lies on the same step, inside the upright bounds, 14 px above
    # the box: it keeps its value.
    assert at(output, [(200, 110), (199, 110)]) == [[200, 200, 200], [0, 0, 0]]


def test_blur_v2_padding_grows_the_blurred_box() -> None:
    plain = changed(_draw(oriented(), noise()), noise())
    padded = changed(_draw(oriented(), noise(), padding=10), noise())

    # (200, 124) is 2.5 px outside the long side of the box.
    assert at(plain, [(200, 124)]) == [False]
    assert at(padded, [(200, 124)]) == [True]
    assert at(padded, OUTSIDE_IN_BOUNDS) == [False] * len(OUTSIDE_IN_BOUNDS)
    assert padded.sum() > plain.sum()


@pytest.mark.parametrize("copy_image", [True, False])
def test_blur_v2_returns_the_image_for_an_empty_oriented_prediction(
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


def test_blur_v2_blurs_the_input_image_without_a_copy() -> None:
    image = workflow_image(noise())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=False,
    )

    assert at(changed(pixels_of(result), noise()), INSIDE) == [True] * len(INSIDE)
    assert np.array_equal(image.numpy_image, pixels_of(result))


def test_blur_v2_blurs_a_quadrilateral() -> None:
    predictions = quadrilateral()
    untouched = UntouchedInput(predictions)

    difference = changed(_draw(predictions, noise()), noise())

    # (215, 110) is inside the upright bounds but right of the slanted side.
    assert at(difference, [(150, 125), (205, 140), (215, 110)]) == [True, True, False]
    low, high = QUADRILATERAL_FOOTPRINT
    assert 0.97 * low <= difference.sum() <= high
    untouched.check()


def test_blur_v2_runs_in_a_workflow_with_oriented_detections() -> None:
    output = run_workflow(
        step={
            "type": TYPE,
            "image": "$inputs.image",
            "predictions": "$inputs.predictions",
            "kernel_size": 15,
        },
        predictions_inputs={"predictions": oriented_payload(TILTED)},
        pixels=_two_halves(),
    )

    assert at(output, [(200, 150), (200, 110)]) == [[107, 107, 107], [200, 200, 200]]


def test_blur_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "blur",
            "images": "$inputs.image",
            "predictions": "$steps.model.predictions",
        }
    )

    assert parsed.type == TYPE
    assert parsed.kernel_size == 15 and parsed.padding == 0
    assert input_kinds(manifest) == ALL_KINDS
    assert_image_output(manifest)
    assert manifest.model_json_schema()["version"] == "v2"
    # The alias of version 1 stays with version 1.
    with pytest.raises(ValueError):
        manifest.model_validate(
            {
                "type": "BlurVisualization",
                "name": "blur",
                "images": "$inputs.image",
                "predictions": "$steps.model.predictions",
            }
        )


def test_blur_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT)
