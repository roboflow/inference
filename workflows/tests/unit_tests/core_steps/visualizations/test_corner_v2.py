"""Corner Visualization v2: corner markers on the corners of the rotated box.

Runs in both data representations (see ``oriented_inputs``).
"""

from typing import Any, List, Optional, Union

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.common.tensor_native import TensorNativePrediction

from .oriented_inputs import (
    ALL_KINDS,
    INSIDE,
    TENSOR,
    TILTED,
    UPRIGHT_KINDS,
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

PREVIOUS = "visualizations.corner.v1"
CURRENT = "visualizations.corner.v2"
TYPE = "roboflow_core/corner_visualization@v2"
RED = {"color_palette": "CUSTOM", "custom_colors": ["#FF0000", "#00FF00"]}
RED_BGR, GREEN_BGR, GREY_BGR = [0, 0, 255], [0, 255, 0], [100, 100, 100]
# By hand, for the tilted box. A marker starts at a corner truncated to a whole
# pixel and runs 15 px along an edge. Corner 0 is (158, 102); the edge to
# corner 1 points along (0.866, 0.5) and the edge to corner 3 along (-0.5, 0.866).
ON_MARKERS = [
    (158, 102),  # corner 0
    (167, 107),  # 10 px towards corner 1
    (153, 111),  # 10 px towards corner 3
    (261, 162),  # corner 1
    (241, 197),  # corner 2
    (138, 137),  # corner 3
]
# 30 px along the edge corner 0 -> corner 1: past the 15 px marker.
BETWEEN_MARKERS = [(184, 117), (210, 132)]
# Corners of the upright bounds, where version 1 puts its markers.
BOUNDS_CORNERS = [(138, 102), (261, 197), (138, 197), (261, 102)]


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
        {"thickness": 2, "corner_length": 30, "color_axis": "INDEX"},
        {"color_axis": "TRACK", **RED},
    ],
)
@pytest.mark.parametrize("copy_image", [True, False])
def test_corner_v2_matches_v1_for_upright_input(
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


def test_corner_v2_puts_the_markers_on_the_corners_of_the_tilted_box() -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, grey(), **RED)

    assert at(output, ON_MARKERS) == [RED_BGR] * len(ON_MARKERS)
    assert at(output, BETWEEN_MARKERS) == [GREY_BGR] * len(BETWEEN_MARKERS)
    assert at(output, BOUNDS_CORNERS) == [GREY_BGR] * len(BOUNDS_CORNERS)
    assert at(output, INSIDE) == [GREY_BGR] * len(INSIDE)
    # Eight markers of 15 px; OpenCV draws thickness 4 four to five pixels
    # wide, and the two markers of a corner share its pixels.
    assert 350 <= changed(output, grey()).sum() <= 8 * 15 * 6
    untouched.check()


def test_corner_v2_draws_an_unturned_oriented_box_as_v1_draws_its_bounds() -> None:
    # The same box as an oriented detection at 0 degrees and as an ordinary one.
    flat = (200.0, 150.0, 120.0, 40.0, 0.0, 0.9, 0, True, "forklift-0", "forklift")
    twin = sv.Detections(
        xyxy=np.array([[140.0, 130.0, 260.0, 170.0]]),
        class_id=np.array([0]),
        confidence=np.array([0.9]),
        data={"class_name": np.array(["forklift"]), "detection_id": np.array(["a"])},
    )
    if TENSOR:
        from roboflow_workflows.execution_engine.v1.dynamic_blocks.representation_boundary import (
            sv_detections_to_native,
        )

        twin = sv_detections_to_native(twin)

    current = _draw(oriented(flat), grey(), corner_length=25, thickness=3)
    previous = pixels_of(
        run_block(
            make_block(block_module(PREVIOUS)),
            image=workflow_image(grey()),
            predictions=twin,
            copy_image=True,
            corner_length=25,
            thickness=3,
        )
    )

    assert np.array_equal(current, previous)
    assert not np.array_equal(current, grey())


@pytest.mark.parametrize(
    "color_axis, tracker_ids, expected",
    [
        ("CLASS", None, [RED_BGR, GREEN_BGR]),
        ("INDEX", None, [RED_BGR, GREEN_BGR]),
        ("TRACK", [1, 0], [GREEN_BGR, RED_BGR]),
        # A tracker id of -1 (a track not confirmed yet) is drawn in grey.
        ("TRACK", [-1, 0], [[128, 128, 128], RED_BGR]),
    ],
)
def test_corner_v2_colors_each_oriented_box_by_the_color_axis(
    color_axis: str, tracker_ids: Optional[List[int]], expected: list
) -> None:
    # Class 0 with corner 0 at (158, 102); class 1, unturned, 60 x 30 around
    # (90, 60), with corner 0 at (60, 45).
    second = (90.0, 60.0, 60.0, 30.0, 0.0, 0.8, 1, False, "pallet-1", "pallet")
    predictions = oriented(TILTED, second)
    if tracker_ids is not None:
        predictions = with_tracker_ids(predictions, tracker_ids)

    output = _draw(predictions, grey(), color_axis=color_axis, **RED)

    assert at(output, [(158, 102), (60, 45)]) == expected


def test_corner_v2_needs_tracker_ids_to_color_by_track() -> None:
    with pytest.raises(ValueError, match="tracker_id"):
        _draw(oriented(), grey(), color_axis="TRACK")


@pytest.mark.parametrize("copy_image", [True, False])
@pytest.mark.parametrize("color_axis", ["CLASS", "INDEX", "TRACK"])
def test_corner_v2_returns_the_image_for_an_empty_oriented_prediction(
    copy_image: bool, color_axis: str
) -> None:
    # An empty prediction carries no tracker ids.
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
    untouched.check()


def test_corner_v2_draws_into_the_input_image_without_a_copy() -> None:
    image = workflow_image(grey())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=False,
        **RED,
    )

    assert at(pixels_of(result), ON_MARKERS) == [RED_BGR] * len(ON_MARKERS)
    assert np.array_equal(image.numpy_image, pixels_of(result))


def test_corner_v2_follows_the_edges_of_a_quadrilateral() -> None:
    predictions = quadrilateral()
    untouched = UntouchedInput(predictions)

    output = _draw(predictions, grey(), **RED)

    # Corner 1 is (200, 100); the edge to corner 2 (220, 150) points along
    # (0.371, 0.928): 10 px along it is (204, 109). The upright bounds have
    # their corner at (220, 100).
    assert at(output, [(200, 100), (204, 109), (190, 100), (220, 150)]) == [RED_BGR] * 4
    assert at(output, [(220, 100), (150, 125)]) == [GREY_BGR] * 2
    untouched.check()


def test_corner_v2_runs_in_a_workflow_with_oriented_detections() -> None:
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

    assert at(output, ON_MARKERS) == [RED_BGR] * len(ON_MARKERS)
    assert at(output, BOUNDS_CORNERS) == [GREY_BGR] * len(BOUNDS_CORNERS)


def test_corner_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "corners",
            "images": "$inputs.image",
            "predictions": "$steps.model.predictions",
        }
    )

    assert parsed.type == TYPE
    assert parsed.thickness == 4 and parsed.corner_length == 15
    assert input_kinds(manifest) == ALL_KINDS
    assert_image_output(manifest)
    assert manifest.model_json_schema()["version"] == "v2"
    # The alias of version 1 stays with version 1.
    with pytest.raises(ValueError):
        manifest.model_validate(
            {
                "type": "CornerVisualization",
                "name": "corners",
                "images": "$inputs.image",
                "predictions": "$steps.model.predictions",
            }
        )


def test_corner_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT)
