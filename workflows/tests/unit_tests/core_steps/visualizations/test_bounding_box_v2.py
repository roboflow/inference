"""Bounding Box Visualization v2: oriented detections and the front edge.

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
    TENSOR,
    TILTED,
    UPRIGHT_KINDS,
    WIDTH,
    UntouchedInput,
    assert_image_output,
    assert_siblings_declare_the_same_block,
    at,
    block_module,
    changed,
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

PREVIOUS = "visualizations.bounding_box.v1"
CURRENT = "visualizations.bounding_box.v2"
TYPE = "roboflow_core/bounding_box_visualization@v2"
RED = {"color_palette": "CUSTOM", "custom_colors": ["#FF0000", "#00FF00"]}
RED_BGR, GREEN_BGR, GREY_BGR = [0, 0, 255], [0, 255, 0], [100, 100, 100]
# By hand, for the tilted box (corners truncated to whole pixels, as
# supervision draws them): (158, 102) -> (261, 162) -> (241, 197) -> (138, 137).
ON_OUTLINE = [(210, 132), (190, 167), (148, 119)]  # middles of three edges
# The front edge runs from corner 1 to corner 2; its middle is (251, 179.5).
# 2.5 px outward along the front axis (0.866, 0.5): covered by a line 6 px
# thick, not by the outline of 2 px.
BESIDE_FRONT_EDGE = [(253, 181)]
# Corners and edge middles of the upright bounds, where version 1 draws.
ON_UPRIGHT_BOUNDS = [(138, 102), (261, 197), (200, 102), (138, 150), (261, 102)]


def _draw(
    predictions: Union[sv.Detections, TensorNativePrediction],
    pixels: np.ndarray,
    **parameters: Any,
) -> np.ndarray:
    block = make_block(block_module(CURRENT))
    result = run_block(
        block,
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
        {"thickness": 5, "roundness": 0.6},
        {"color_axis": "INDEX", "color_palette": "ROBOFLOW"},
        {"color_axis": "TRACK", **RED},
        {"front_edge": False},
    ],
)
@pytest.mark.parametrize("copy_image", [True, False])
def test_bounding_box_v2_matches_v1_for_upright_input(
    kind: str, parameters: dict, copy_image: bool
) -> None:
    outputs = []
    for path in (PREVIOUS, CURRENT):
        block = make_block(block_module(path))
        image = workflow_image(noise())
        known = {
            name: value
            for name, value in parameters.items()
            if name in block.get_manifest().model_fields
        }
        result = run_block(
            block,
            image=image,
            predictions=upright(kind),
            copy_image=copy_image,
            **known,
        )
        outputs.append((pixels_of(result), image.numpy_image))

    (previous, previous_input), (current, current_input) = outputs
    assert np.array_equal(current, previous)
    assert np.array_equal(current_input, previous_input)
    if kind != "empty":
        assert not np.array_equal(current, noise())


@pytest.mark.skipif(not TENSOR, reason="the GPU painter exists in tensor mode only")
@pytest.mark.parametrize("roundness", [0.0, 0.5])
def test_bounding_box_v2_matches_v1_on_an_image_held_as_a_tensor(
    roundness: float,
) -> None:
    import torch
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    outputs = []
    for path in (PREVIOUS, CURRENT):
        block = make_block(block_module(path))
        image = WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="image"),
            tensor_image=torch.from_numpy(
                np.ascontiguousarray(noise().transpose(2, 0, 1))
            ),
        )
        result = run_block(
            block,
            image=image,
            predictions=upright("object_detection"),
            copy_image=True,
            roundness=roundness,
        )
        # Both versions take the tensor painter: the output is a tensor too.
        assert result["image"].is_tensor_materialised()
        outputs.append(pixels_of(result))

    assert np.array_equal(outputs[1], outputs[0])


@pytest.mark.skipif(not TENSOR, reason="the GPU painter exists in tensor mode only")
@pytest.mark.parametrize("copy_image", [True, False])
def test_bounding_box_v2_draws_oriented_boxes_on_an_image_held_as_a_tensor(
    copy_image: bool,
) -> None:
    import torch
    from roboflow_workflows.execution_engine.entities.base import (
        ImageParentMetadata,
        WorkflowImageData,
    )

    image = WorkflowImageData(
        parent_metadata=ImageParentMetadata(parent_id="image"),
        tensor_image=torch.full((3, HEIGHT, WIDTH), 100, dtype=torch.uint8),
    )

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=copy_image,
        **RED,
    )

    # The tensor painter draws upright rectangles only: an oriented box is
    # drawn on the host, as on any other image.
    output = pixels_of(result)
    assert at(output, ON_OUTLINE + BESIDE_FRONT_EDGE) == [RED_BGR] * 4
    assert at(output, ON_UPRIGHT_BOUNDS) == [GREY_BGR] * len(ON_UPRIGHT_BOUNDS)
    # Without a copy the input image shows the drawing too.
    assert np.array_equal(image.numpy_image, output) is not copy_image


def test_bounding_box_v2_draws_the_outline_of_the_tilted_box() -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, grey(), front_edge=False, **RED)

    assert at(output, ON_OUTLINE) == [RED_BGR] * len(ON_OUTLINE)
    assert at(output, INSIDE) == [GREY_BGR] * len(INSIDE)
    assert at(output, ON_UPRIGHT_BOUNDS) == [GREY_BGR] * len(ON_UPRIGHT_BOUNDS)
    assert at(output, BESIDE_FRONT_EDGE) == [GREY_BGR]
    # A closed outline around a 120 x 40 box is 320 px long; OpenCV draws a
    # line of thickness 2 two to three pixels wide.
    assert 640 <= changed(output, grey()).sum() <= 1100
    untouched.check()


def test_bounding_box_v2_marks_the_front_edge_of_a_class_with_a_front() -> None:
    predictions = oriented()

    without = _draw(predictions, grey(), front_edge=False, **RED)
    marked = _draw(predictions, grey(), front_edge=True, **RED)
    default = _draw(predictions, grey(), **RED)

    assert at(marked, BESIDE_FRONT_EDGE) == [RED_BGR]
    assert np.array_equal(default, marked)
    # One line of 40 px with thickness 6 instead of 2: about 40 * 4 more pixels.
    extra = changed(marked, grey()).sum() - changed(without, grey()).sum()
    assert 120 <= extra <= 260
    # Only the neighbourhood of the front edge differs.
    ys, xs = np.nonzero(changed(marked, without))
    assert xs.min() >= 235 and xs.max() <= 268 and ys.min() >= 156 and ys.max() <= 204


def test_bounding_box_v2_draws_no_front_edge_for_a_class_without_a_front() -> None:
    pallet = (200.0, 150.0, 120.0, 40.0, 30.0, 0.9, 1, False, "pallet-1", "pallet")

    without = _draw(oriented(pallet), grey(), front_edge=False, **RED)
    marked = _draw(oriented(pallet), grey(), front_edge=True, **RED)

    assert np.array_equal(marked, without)
    # Class id 1 takes the second palette color.
    assert at(marked, ON_OUTLINE) == [GREEN_BGR] * len(ON_OUTLINE)


@pytest.mark.parametrize(
    "color_axis, expected",
    [("CLASS", [RED_BGR, GREEN_BGR]), ("INDEX", [RED_BGR, GREEN_BGR])],
)
def test_bounding_box_v2_front_edge_takes_the_color_of_its_box(
    color_axis: str, expected: list
) -> None:
    # Two boxes with a front, of class 0 and class 1.
    truck = (90.0, 60.0, 60.0, 30.0, 0.0, 0.8, 1, True, "truck-1", "truck")

    output = _draw(oriented(TILTED, truck), grey(), color_axis=color_axis, **RED)

    # Second box: upright, 60 x 30 around (90, 60); its front edge is the
    # right side x = 120, from y = 45 to y = 75. 2 px to the right of it:
    assert at(output, BESIDE_FRONT_EDGE + [(122, 60)]) == expected


def test_bounding_box_v2_colors_by_tracker_id() -> None:
    predictions = with_tracker_ids(oriented(), [1])

    output = _draw(predictions, grey(), color_axis="TRACK", **RED)

    assert at(output, ON_OUTLINE + BESIDE_FRONT_EDGE) == [GREEN_BGR] * 4


def test_bounding_box_v2_ignores_roundness_for_oriented_boxes() -> None:
    square = _draw(oriented(), grey(), roundness=0.0)
    rounded = _draw(oriented(), grey(), roundness=0.8)

    assert np.array_equal(rounded, square)


@pytest.mark.parametrize("copy_image", [True, False])
@pytest.mark.parametrize("color_axis", ["CLASS", "INDEX", "TRACK"])
def test_bounding_box_v2_returns_the_image_for_an_empty_oriented_prediction(
    copy_image: bool, color_axis: str
) -> None:
    # An empty prediction carries no tracker ids. `front_edge` keeps its
    # default: on.
    predictions = empty_oriented()
    untouched = UntouchedInput(predictions)
    image = workflow_image(noise())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=predictions,
        copy_image=copy_image,
        color_axis=color_axis,
    )

    assert np.array_equal(pixels_of(result), noise())
    assert np.array_equal(image.numpy_image, noise())
    untouched.check()


def test_bounding_box_v2_draws_into_the_input_image_without_a_copy() -> None:
    image = workflow_image(grey())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=False,
        **RED,
    )

    assert at(pixels_of(result), ON_OUTLINE) == [RED_BGR] * len(ON_OUTLINE)
    assert np.array_equal(image.numpy_image, pixels_of(result))


def test_bounding_box_v2_joins_the_corners_of_a_quadrilateral() -> None:
    predictions = quadrilateral()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, grey(), **RED)

    # Corners (100, 100), (200, 100), (220, 150), (100, 150): the slanted side
    # passes through (210, 125); the upright bounds would pass through (220, 110).
    assert at(output, [(150, 100), (210, 125), (160, 150), (100, 125)]) == [RED_BGR] * 4
    assert at(output, [(220, 110), (150, 125)]) == [GREY_BGR] * 2
    untouched.check()


def test_bounding_box_v2_runs_in_a_workflow_with_oriented_detections() -> None:
    output = run_workflow(
        step={
            "type": TYPE,
            "image": "$inputs.image",
            "predictions": "$inputs.predictions",
            "color_palette": "CUSTOM",
            "custom_colors": ["#FF0000"],
        },
        predictions_inputs={"predictions": oriented_payload(TILTED)},
        pixels=grey(),
    )

    assert output.shape == (HEIGHT, WIDTH, 3)
    assert at(output, ON_OUTLINE + BESIDE_FRONT_EDGE) == [RED_BGR] * 4
    assert at(output, ON_UPRIGHT_BOUNDS) == [GREY_BGR] * len(ON_UPRIGHT_BOUNDS)


def test_bounding_box_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "boxes",
            "images": "$inputs.image",
            "predictions": "$steps.model.predictions",
        }
    )

    assert parsed.type == TYPE
    assert parsed.front_edge is True and parsed.thickness == 2
    assert input_kinds(manifest) == ALL_KINDS
    assert_image_output(manifest)
    assert manifest.model_json_schema()["version"] == "v2"
    # The alias of version 1 stays with version 1.
    with pytest.raises(ValueError):
        manifest.model_validate(
            {
                "type": "BoundingBoxVisualization",
                "name": "boxes",
                "images": "$inputs.image",
                "predictions": "$steps.model.predictions",
            }
        )


def test_bounding_box_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT)
