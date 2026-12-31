"""The real oriented (OBB) model through the visualization versions that draw oriented boxes.

One workflow fans the model output into Bounding Box v2 (with and without the
front edge), Color v2, Corner v2, Blur v2, Pixelate v2, Background Color v2,
Label v3, Model Comparison v2 (all predictions against the forklifts a
Detections Filter keeps) and the deprecated Oriented Box Visualization v1.
Rich Label v2 is left out: its fonts are downloaded at test time.

Every pixel check is derived from the expected model output below and the
tolerances the oriented detection test allows (2 px on the box, 0.01 rad on the
angle). The tilted forklift box is the discriminating case: the corner of its
upright bounds lies far outside the rotated box, so a block that draws the
upright box changes it and a block that draws the rotated box does not.
"""

import math
import os
from typing import List, Tuple

import cv2
import numpy as np
import pytest
import requests
from roboflow_workflows.core_steps.common.entities import StepExecutionMode
from roboflow_workflows.core_steps.common.oriented import serialise_native_obb
from roboflow_workflows.core_steps.visualizations.common.utils import str_to_color
from roboflow_workflows.execution_engine.core import ExecutionEngine

from inference.core.env import (
    MAX_ACTIVE_MODELS,
    USE_INFERENCE_MODELS,
    WORKFLOWS_MAX_CONCURRENT_STEPS,
)
from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)
from inference.core.managers.base import ModelManager
from inference.core.managers.decorators.fixed_size_cache import WithFixedSizeCache
from inference.core.registries.roboflow import RoboflowModelRegistry
from inference.models.utils import ROBOFLOW_MODEL_TYPES

# The model, image and expected output of test_workflow_with_oriented_object_detection.py.
MODEL_ID = "paul-guerrie-tang1/obb-for-inference-test-7-rfdetr-obb-preview-2xl-t1"
IMAGE_URL = "https://storage.googleapis.com/roboflow-tests-assets/test-images/forklift-and-scissor-lift.jpg"
CLASS_HEADING = {"forklift": True, "obb-v1": False, "scissor-lift": False}
# [cx, cy, width, height, theta]: original-image pixels, clockwise radians; a forklift's front is its +x axis.
EXPECTED = [
    ("scissor-lift", False, 0.9918, [191.58, 397.38, 240.96, 279.12, 0.180]),
    ("forklift", True, 0.9845, [1153.33, 428.37, 490.85, 192.93, -2.464]),
]
SCISSOR_LIFT = EXPECTED[0][3]
FORKLIFT = EXPECTED[1][3]
OBB_API_KEY = os.environ.get("OBB_API_KEY")

# Tolerances of the reference test.
BOX_TOLERANCE = 2.0  # px, on cx, cy, width and height
ANGLE_TOLERANCE = 0.01  # rad
CONFIDENCE_TOLERANCE = 0.01
# The thickest line a block below draws: the front edge, 3 x the default
# thickness of 2 px (FRONT_EDGE_THICKNESS_FACTOR in Bounding Box v2).
HALF_THICKEST_LINE = 3
GREEN_BGR = list(str_to_color("GREEN").as_bgr())  # Model Comparison v2 `color_a`
BLACK_BGR = [0, 0, 0]  # Background Color v2 and Model Comparison v2 background

pytestmark = pytest.mark.skipif(
    not USE_INFERENCE_MODELS,
    reason="Native oriented object detection requires USE_INFERENCE_MODELS=true",
)

FORKLIFTS_ONLY = [
    {
        "type": "DetectionsFilter",
        "filter_operation": {
            "type": "StatementGroup",
            "statements": [
                {
                    "type": "BinaryStatement",
                    "left_operand": {
                        "type": "DynamicOperand",
                        "operations": [
                            {
                                "type": "ExtractDetectionProperty",
                                "property_name": "class_name",
                            }
                        ],
                    },
                    "comparator": {"type": "in (Sequence)"},
                    "right_operand": {"type": "StaticOperand", "value": ["forklift"]},
                }
            ],
        },
    }
]
# Output name -> step: every step draws on the input image from the model output.
VISUALIZATIONS = {
    "boxes": {"type": "roboflow_core/bounding_box_visualization@v2"},
    "boxes_without_front": {
        "type": "roboflow_core/bounding_box_visualization@v2",
        "front_edge": False,
    },
    "fill": {"type": "roboflow_core/color_visualization@v2"},
    "corners": {"type": "roboflow_core/corner_visualization@v2"},
    "blur": {"type": "roboflow_core/blur_visualization@v2"},
    "pixelate": {"type": "roboflow_core/pixelate_visualization@v2"},
    "background": {
        "type": "roboflow_core/background_color_visualization@v2",
        "opacity": 1.0,
    },
    "labels": {
        "type": "roboflow_core/label_visualization@v3",
        "text_position": "CENTER",
    },
    "oriented_v1": {"type": "roboflow_core/oriented_box_visualization@v1"},
}
WORKFLOW = {
    "version": "1.0",
    "inputs": [
        {"type": "WorkflowImage", "name": "image"},
        {"type": "WorkflowParameter", "name": "model_id", "default_value": MODEL_ID},
        {"type": "WorkflowParameter", "name": "confidence", "default_value": 0.5},
    ],
    "steps": [
        {
            "type": "roboflow_core/roboflow_oriented_object_detection_model@v1",
            "name": "model",
            "images": "$inputs.image",
            "model_id": "$inputs.model_id",
            "confidence": "$inputs.confidence",
        },
        {
            "type": "roboflow_core/detections_filter@v1",
            "name": "forklifts",
            "predictions": "$steps.model.predictions",
            "operations": FORKLIFTS_ONLY,
        },
        {
            # Model A: both boxes. Model B: the forklift only.
            "type": "roboflow_core/model_comparison_visualization@v2",
            "name": "comparison",
            "image": "$inputs.image",
            "predictions_a": "$steps.model.predictions",
            "predictions_b": "$steps.forklifts.predictions",
            "opacity": 1.0,
        },
    ]
    + [
        dict(
            step,
            name=name,
            image="$inputs.image",
            predictions="$steps.model.predictions",
        )
        for name, step in VISUALIZATIONS.items()
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.model.predictions",
        },
        {
            "type": "JsonField",
            "name": "forklifts",
            "selector": "$steps.forklifts.predictions",
        },
    ]
    + [
        {"type": "JsonField", "name": name, "selector": f"$steps.{name}.image"}
        for name in [*VISUALIZATIONS, "comparison"]
    ],
}


@pytest.fixture(scope="module")
def forklift_and_scissor_lift_image() -> np.ndarray:
    response = requests.get(IMAGE_URL, timeout=60)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "Could not decode test image"
    return image


@pytest.fixture(scope="module")
def outputs(forklift_and_scissor_lift_image: np.ndarray) -> dict:
    """Run the workflow once for the module.

    The conftest `model_manager` fixture is function-scoped, so this builds the
    same provider (conftest: raw_model_manager -> model_manager) for the module,
    and the model loads and runs once for all tests below.
    """
    model_manager = ModelManagerModelsProvider(
        WithFixedSizeCache(
            ModelManager(model_registry=RoboflowModelRegistry(ROBOFLOW_MODEL_TYPES)),
            max_size=MAX_ACTIVE_MODELS,
        )
    )
    execution_engine = ExecutionEngine.init(
        workflow_definition=WORKFLOW,
        init_parameters={
            "workflows_core.model_manager": model_manager,
            "workflows_core.api_key": OBB_API_KEY,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        },
        max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
    )
    result = execution_engine.run(
        runtime_parameters={"image": forklift_and_scissor_lift_image.copy()}
    )
    assert len(result) == 1, "Single image provided - single output expected"
    return result[0]


# --- Expected geometry -----------------------------------------------------


def _to_image(obb: List[float], u: float, v: float) -> Tuple[float, float]:
    """Map box-local (u, v) (u along the width, the front is +u) to image pixels.

    Clockwise theta in image coordinates (y down) is the ordinary rotation:
    x = cx + u cos(theta) - v sin(theta), y = cy + u sin(theta) + v cos(theta).
    """
    cx, cy, _, _, theta = obb
    return (
        cx + u * math.cos(theta) - v * math.sin(theta),
        cy + u * math.sin(theta) + v * math.cos(theta),
    )


def _to_local(obb: List[float], x: float, y: float) -> Tuple[float, float]:
    cx, cy, _, _, theta = obb
    dx, dy = x - cx, y - cy
    return (
        dx * math.cos(theta) + dy * math.sin(theta),
        -dx * math.sin(theta) + dy * math.cos(theta),
    )


def _tolerance(u: float, v: float) -> float:
    """How far (px) the drawn point for box-local (u, v) may be from the expected one.

    centre:  +-2 px on cx and cy           -> up to 2 * sqrt(2)
    size:    +-2 px on width and height    -> +-1 px on each half side, up to sqrt(2)
    angle:   +-0.01 rad at radius r        -> up to 0.01 * r (chord <= arc)
    drawing: corners truncated to integers -> up to 1
    """
    return (
        BOX_TOLERANCE * math.sqrt(2)
        + BOX_TOLERANCE / 2 * math.sqrt(2)
        + ANGLE_TOLERANCE * math.hypot(u, v)
        + 1
    )


def _radius(u: float, v: float) -> int:
    """Window half-size around a sample point: the tolerance plus half the thickest line."""
    return math.ceil(_tolerance(u, v)) + HALF_THICKEST_LINE


def _outside_by(obb: List[float], x: float, y: float) -> float:
    """A lower bound of the distance from (x, y) to the box, 0 or less inside it."""
    u, v = _to_local(obb, x, y)
    return max(abs(u) - obb[2] / 2, abs(v) - obb[3] / 2)


def _edge_midpoints(obb: List[float]) -> List[Tuple[float, float]]:
    # Box-local; the front edge is +u (corner 1 -> corner 2), the back edge -u.
    w, h = obb[2], obb[3]
    return [(w / 2, 0.0), (-w / 2, 0.0), (0.0, h / 2), (0.0, -h / 2)]


def _corners(obb: List[float]) -> List[Tuple[float, float]]:
    w, h = obb[2], obb[3]
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]


def _upright_corner(obb: List[float], inset: bool) -> Tuple[float, float, int]:
    """The corner of the upright bounds farthest from the rotated box, as (x, y, radius).

    `inset` moves it into the bounds by its tolerance plus its radius, so a
    block that fills the upright bounds covers the whole window around it.
    """
    corners = [_to_image(obb, u, v) for u, v in _corners(obb)]
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    x, y = max(
        ((x, y) for x in (min(xs), max(xs)) for y in (min(ys), max(ys))),
        key=lambda point: _outside_by(obb, *point),
    )
    u, v = _to_local(obb, x, y)
    radius = _radius(u, v)
    if inset:
        step = math.ceil(_tolerance(u, v)) + radius + 1
        x += step if x == min(xs) else -step
        y += step if y == min(ys) else -step
    # The window must stay clear of the box, its tolerance and its lines.
    assert _outside_by(obb, x, y) > _tolerance(u, v) + radius + HALF_THICKEST_LINE
    return x, y, radius


# A forklift point on its long axis, near the front: inside the rotated box but
# outside an upright w x h box at the same centre (a block that drops theta).
# Box-local u = 210 < w/2 = 245.4; image point (989.7, 296.7), above the
# upright box's top y = cy - h/2 = 331.9. Both margins are checked below.
FORKLIFT_INTERIOR = (210.0, 0.0)


def _check_forklift_interior() -> None:
    u, v = FORKLIFT_INTERIOR
    clearance = _tolerance(u, v) + _radius(u, v) + HALF_THICKEST_LINE
    assert -_outside_by(FORKLIFT, *_to_image(FORKLIFT, u, v)) > clearance
    upright_same_size = [*FORKLIFT[:4], 0.0]
    assert _outside_by(upright_same_size, *_to_image(FORKLIFT, u, v)) > clearance


def _window(image: np.ndarray, x: float, y: float, radius: int) -> np.ndarray:
    x, y = int(round(x)), int(round(y))
    return image[y - radius : y + radius + 1, x - radius : x + radius + 1]


def _changed_near(
    output: np.ndarray, source: np.ndarray, obb: List[float], u: float, v: float
) -> bool:
    x, y = _to_image(obb, u, v)
    radius = _radius(u, v)
    return not np.array_equal(
        _window(output, x, y, radius), _window(source, x, y, radius)
    )


def _image(outputs: dict, name: str) -> np.ndarray:
    return outputs[name].numpy_image


# --- Tests -------------------------------------------------------------------


def test_the_model_and_the_filter_give_the_boxes_the_pixel_checks_expect(
    outputs: dict,
) -> None:
    def rows(name: str, expected_count: int) -> dict:
        native = serialise_native_obb(outputs[name])
        assert native["image"] == {"width": 1920, "height": 1200}
        assert len(native["predictions"]) == expected_count, name
        return {row["class"]: row for row in native["predictions"]}

    predictions = rows("predictions", expected_count=len(EXPECTED))
    assert sorted(predictions) == sorted(name for name, *_ in EXPECTED)
    for class_name, heading, confidence, obb in EXPECTED:
        row = predictions[class_name]
        assert row["heading"] is heading, class_name
        assert row["confidence"] == pytest.approx(confidence, abs=CONFIDENCE_TOLERANCE)
        assert row["obb"][:4] == pytest.approx(obb[:4], abs=BOX_TOLERANCE), class_name
        wrapped = (row["obb"][4] - obb[4] + math.pi) % (2 * math.pi) - math.pi
        assert abs(wrapped) < ANGLE_TOLERANCE, class_name
    forklifts = rows("forklifts", expected_count=1)
    assert list(forklifts) == ["forklift"], "the filter keeps the forklift only"
    assert forklifts["forklift"]["obb"] == predictions["forklift"]["obb"]


@pytest.mark.parametrize("name", [*VISUALIZATIONS, "comparison"])
def test_every_visualization_keeps_the_input_shape(
    outputs: dict, forklift_and_scissor_lift_image: np.ndarray, name: str
) -> None:
    output = _image(outputs, name)

    assert output.shape == forklift_and_scissor_lift_image.shape, name
    assert not np.array_equal(output, forklift_and_scissor_lift_image), name


@pytest.mark.parametrize("name", ["boxes", "boxes_without_front", "oriented_v1"])
def test_box_outlines_follow_the_rotated_boxes(
    outputs: dict, forklift_and_scissor_lift_image: np.ndarray, name: str
) -> None:
    output, source = _image(outputs, name), forklift_and_scissor_lift_image

    for obb in (SCISSOR_LIFT, FORKLIFT):
        for u, v in _edge_midpoints(obb):
            assert _changed_near(
                output, source, obb, u, v
            ), f"{name}: nothing drawn near the edge point {(u, v)} of {obb}"
    x, y, radius = _upright_corner(FORKLIFT, inset=False)
    assert np.array_equal(
        _window(output, x, y, radius), _window(source, x, y, radius)
    ), f"{name}: drew at the corner of the upright bounds of the forklift ({x:.0f}, {y:.0f})"


def test_corners_are_drawn_at_the_rotated_corners(
    outputs: dict, forklift_and_scissor_lift_image: np.ndarray
) -> None:
    output, source = _image(outputs, "corners"), forklift_and_scissor_lift_image

    for obb in (SCISSOR_LIFT, FORKLIFT):
        for u, v in _corners(obb):
            assert _changed_near(
                output, source, obb, u, v
            ), f"nothing drawn near the corner {(u, v)} of {obb}"
        # Corner markers are 15 px long (Corner v2 default); half sides are >= 96 px.
        for u, v in _edge_midpoints(obb):
            assert not _changed_near(
                output, source, obb, u, v
            ), f"drew at the edge midpoint {(u, v)} of {obb}: full outline, not corners"
    x, y, radius = _upright_corner(FORKLIFT, inset=False)
    assert np.array_equal(
        _window(output, x, y, radius), _window(source, x, y, radius)
    ), "drew at the corner of the upright bounds of the forklift"


def test_the_front_edge_marks_the_forklift_front_only(
    outputs: dict, forklift_and_scissor_lift_image: np.ndarray
) -> None:
    with_front = _image(outputs, "boxes")
    without_front = _image(outputs, "boxes_without_front")
    source = forklift_and_scissor_lift_image
    w, h = FORKLIFT[2], FORKLIFT[3]

    assert _changed_near(
        with_front, without_front, FORKLIFT, w / 2, 0.0
    ), "no front edge drawn on the forklift's +x side"
    assert not _changed_near(
        with_front, without_front, FORKLIFT, -w / 2, 0.0
    ), "the forklift's back edge was marked as its front"
    # The front line is 3 x the 2 px outline = 6 px thick. Redraw the expected
    # pixels from the forklift the model actually returned (the block truncates
    # the corners and draws corner 1 -> corner 2 over the 2 px outline): the
    # pixels `boxes` adds over `boxes_without_front` near the front must match
    # a 6 px line better than a 4 px one (a factor of 2 instead of 3).
    actual = next(
        row["obb"]
        for row in serialise_native_obb(outputs["predictions"])["predictions"]
        if row["class"] == "forklift"
    )
    corners = np.array([_to_image(actual, u, v) for u, v in _corners(actual)])
    corners = corners.astype(np.int32)
    x, y = _to_image(actual, actual[2] / 2, 0.0)
    radius = _radius(w / 2, 0.0)

    def front_line_pixels(line_thickness: int) -> int:
        outline = np.zeros(source.shape[:2], dtype=np.uint8)
        cv2.drawContours(outline, [corners], 0, 1, thickness=2)
        line = np.zeros_like(outline)
        cv2.line(
            line,
            tuple(corners[1].tolist()),
            tuple(corners[2].tolist()),
            1,
            thickness=line_thickness,
        )
        # Line pixels not already in the outline.
        in_line_only = _window(line, x, y, radius) > _window(outline, x, y, radius)
        return int(in_line_only.sum())

    added = int(
        (_window(with_front, x, y, radius) != _window(without_front, x, y, radius))
        .any(axis=-1)
        .sum()
    )
    six_px, four_px = front_line_pixels(6), front_line_pixels(4)
    assert abs(added - six_px) < abs(added - four_px), (
        f"the front edge adds {added} px near the forklift front: expected about "
        f"{six_px} for a 6 px line, not {four_px} for a 4 px one"
    )
    for v in (h / 2, -h / 2):
        assert not _changed_near(
            with_front, without_front, FORKLIFT, 0.0, v
        ), f"a side edge (0, {v}) of the forklift differs between the two variants"
    # The scissor lift has no front: the two images agree over its whole box.
    corners = [_to_image(SCISSOR_LIFT, u, v) for u, v in _corners(SCISSOR_LIFT)]
    radius = _radius(SCISSOR_LIFT[2] / 2, SCISSOR_LIFT[3] / 2)
    x_min = int(min(x for x, _ in corners)) - radius
    x_max = int(max(x for x, _ in corners)) + radius
    y_min = int(min(y for _, y in corners)) - radius
    y_max = int(max(y for _, y in corners)) + radius
    assert np.array_equal(
        with_front[y_min : y_max + 1, x_min : x_max + 1],
        without_front[y_min : y_max + 1, x_min : x_max + 1],
    ), "a front edge was drawn on the scissor lift, whose class has no front"


# Label v3 is not here: its CENTER anchor is the same for a rotated box and its
# upright bounds, so it cannot tell them apart.
@pytest.mark.parametrize("name", ["fill", "blur", "pixelate"])
def test_region_blocks_work_inside_the_rotated_box_only(
    outputs: dict, forklift_and_scissor_lift_image: np.ndarray, name: str
) -> None:
    output, source = _image(outputs, name), forklift_and_scissor_lift_image

    for obb in (SCISSOR_LIFT, FORKLIFT):
        assert _changed_near(
            output, source, obb, 0.0, 0.0
        ), f"{name}: nothing changed at the centre of {obb}"
    _check_forklift_interior()
    assert _changed_near(
        output, source, FORKLIFT, *FORKLIFT_INTERIOR
    ), f"{name}: nothing changed inside the forklift's rotated box near its front"
    x, y, radius = _upright_corner(FORKLIFT, inset=True)
    assert np.array_equal(
        _window(output, x, y, radius), _window(source, x, y, radius)
    ), f"{name}: changed the upright bounds of the forklift outside its rotated box"


def test_background_color_keeps_the_rotated_boxes_only(
    outputs: dict, forklift_and_scissor_lift_image: np.ndarray
) -> None:
    output, source = _image(outputs, "background"), forklift_and_scissor_lift_image
    # A window around the centre, radius <= the tolerance at the centre plus
    # the line half-width, lies well inside both boxes (half sides >= 96 px).
    radius = _radius(0.0, 0.0)

    for obb in (SCISSOR_LIFT, FORKLIFT):
        x, y = obb[0], obb[1]
        assert np.array_equal(
            _window(output, x, y, radius), _window(source, x, y, radius)
        ), f"the box {obb} was painted"
    _check_forklift_interior()
    assert not _changed_near(
        output, source, FORKLIFT, *FORKLIFT_INTERIOR
    ), "the forklift's rotated box was painted near its front"
    x, y, radius = _upright_corner(FORKLIFT, inset=True)
    assert (
        _window(output, x, y, radius) == BLACK_BGR
    ).all(), "the upright bounds of the forklift outside its rotated box kept the image"


def test_model_comparison_colors_what_only_model_a_found(
    outputs: dict, forklift_and_scissor_lift_image: np.ndarray
) -> None:
    output, source = _image(outputs, "comparison"), forklift_and_scissor_lift_image
    radius = _radius(0.0, 0.0)

    # Scissor lift: model A only -> `color_a`, opaque.
    x, y = SCISSOR_LIFT[0], SCISSOR_LIFT[1]
    assert (
        _window(output, x, y, radius) == GREEN_BGR
    ).all(), "the scissor lift, found by model A only, is not green"
    # Forklift: both models agree -> the image stays.
    x, y = FORKLIFT[0], FORKLIFT[1]
    assert np.array_equal(
        _window(output, x, y, radius), _window(source, x, y, radius)
    ), "the forklift, found by both models, was painted"
    _check_forklift_interior()
    assert not _changed_near(
        output, source, FORKLIFT, *FORKLIFT_INTERIOR
    ), "the forklift, found by both models, was painted near its front"
    # Upright bounds of the forklift outside its rotated box: neither model -> background.
    x, y, radius = _upright_corner(FORKLIFT, inset=True)
    assert (
        _window(output, x, y, radius) == BLACK_BGR
    ).all(), (
        "the upright bounds of the forklift outside its rotated box are not background"
    )
