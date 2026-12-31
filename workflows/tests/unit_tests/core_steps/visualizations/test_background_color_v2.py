"""Background Color Visualization v2: the rotated box stays clear, not its bounds.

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
    count_within,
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

PREVIOUS = "visualizations.background_color.v1"
CURRENT = "visualizations.background_color.v2"
TYPE = "roboflow_core/background_color_visualization@v2"
BLACK_BGR = [0, 0, 0]


def _bright_noise() -> np.ndarray:
    """Noise without a black pixel: a kept pixel differs from the background."""
    return np.maximum(noise(), 1)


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


def _kept(output: np.ndarray, source: np.ndarray) -> np.ndarray:
    return (output == source).all(axis=2)


@pytest.mark.parametrize("kind", UPRIGHT_KINDS)
@pytest.mark.parametrize("parameters", [{}, {"color": "#00FF00", "opacity": 1.0}])
@pytest.mark.parametrize("copy_image", [True, False])
def test_background_color_v2_matches_v1_for_upright_input(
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
    assert not np.array_equal(current, noise())


def test_background_color_v2_keeps_the_tilted_box_and_covers_its_bounds() -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)
    source = _bright_noise()

    output = _draw(predictions, source, color="BLACK", opacity=1.0)

    assert at(output, INSIDE) == at(source, INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [BLACK_BGR] * len(OUTSIDE_IN_BOUNDS)
    assert count_within(_kept(output, source).sum(), TILTED_FOOTPRINT)
    # Everything that is not kept is the background color.
    assert not output[~_kept(output, source)].any()
    untouched.check()


def test_background_color_v2_blends_the_background_with_the_given_opacity() -> None:
    source = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)

    output = _draw(oriented(), source, color="WHITE", opacity=0.5)

    # Half of white (255) and half of grey (100) outside; the box keeps 100.
    assert np.allclose(at(output, OUTSIDE_IN_BOUNDS), 177.5, atol=0.6)
    assert at(output, INSIDE) == [[100, 100, 100]] * len(INSIDE)


def test_background_color_v2_covers_everything_for_an_empty_oriented_prediction() -> (
    None
):
    predictions = empty_oriented()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, _bright_noise(), color="BLACK", opacity=1.0)

    assert not output.any()
    untouched.check()


def test_background_color_v2_keeps_a_quadrilateral() -> None:
    predictions = quadrilateral()
    untouched = UntouchedInput(predictions)
    source = _bright_noise()

    output = _draw(predictions, source, color="BLACK", opacity=1.0)

    # (215, 110) is inside the upright bounds but right of the slanted side.
    assert at(output, [(150, 125), (205, 140)]) == at(source, [(150, 125), (205, 140)])
    assert at(output, [(215, 110)]) == [BLACK_BGR]
    assert count_within(_kept(output, source).sum(), QUADRILATERAL_FOOTPRINT)
    untouched.check()


def test_background_color_v2_runs_in_a_workflow_with_oriented_detections() -> None:
    source = _bright_noise()

    output = run_workflow(
        step={
            "type": TYPE,
            "image": "$inputs.image",
            "predictions": "$inputs.predictions",
            "color": "BLACK",
            "opacity": 1.0,
        },
        predictions_inputs={"predictions": oriented_payload(TILTED)},
        pixels=source,
    )

    assert at(output, INSIDE) == at(source, INSIDE)
    assert at(output, OUTSIDE_IN_BOUNDS) == [BLACK_BGR] * len(OUTSIDE_IN_BOUNDS)


def test_background_color_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "background",
            "images": "$inputs.image",
            "predictions": "$steps.model.predictions",
        }
    )

    assert parsed.type == TYPE
    assert parsed.color == "BLACK" and parsed.opacity == 0.5
    assert input_kinds(manifest) == ALL_KINDS
    assert_image_output(manifest)
    assert manifest.model_json_schema()["version"] == "v2"
    # The alias of version 1 stays with version 1.
    with pytest.raises(ValueError):
        manifest.model_validate(
            {
                "type": "BackgroundColorVisualization",
                "name": "background",
                "images": "$inputs.image",
                "predictions": "$steps.model.predictions",
            }
        )


def test_background_color_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT)
