from typing import Any, Type

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.query_language.entities.operations import (
    SequenceLength,
)
from roboflow_workflows.core_steps.visualizations.text_display.v1 import (
    BlockManifest,
    TextDisplayVisualizationBlockV1,
    format_text_with_parameters,
)
from roboflow_workflows.errors import RuntimeInputError, StepExecutionError
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ImageParentMetadata,
    WorkflowImageData,
)

OUT_OF_RANGE_VALUES = [
    ("font_scale", 0.09),
    ("font_scale", 10.1),
    ("font_scale", float("nan")),
    ("font_scale", float("inf")),
    ("font_thickness", 0),
    ("font_thickness", 11),
    ("padding", -1),
    ("border_radius", -1),
]


def test_text_display_validation_when_valid_manifest_is_given() -> None:
    # given
    data = {
        "type": "roboflow_core/text_display@v1",
        "name": "text_display1",
        "image": "$inputs.image",
        "text": "Hello World",
    }

    # when
    result = BlockManifest.model_validate(data)

    # then
    assert result.type == "roboflow_core/text_display@v1"
    assert result.name == "text_display1"
    assert result.image == "$inputs.image"
    assert result.text == "Hello World"


def test_text_display_validation_when_full_manifest_is_given() -> None:
    # given
    data = {
        "type": "roboflow_core/text_display@v1",
        "name": "text_display1",
        "image": "$inputs.image",
        "text": "Count: {{ $parameters.count }}",
        "text_parameters": {"count": "$steps.model.predictions"},
        "text_parameters_operations": {"count": [{"type": "SequenceLength"}]},
        "text_color": "WHITE",
        "background_color": "BLACK",
        "background_opacity": 0.8,
        "font_scale": 1.5,
        "font_thickness": 2,
        "padding": 15,
        "text_align": "center",
        "border_radius": 5,
        "position_mode": "relative",
        "anchor": "top_left",
        "offset_x": 10,
        "offset_y": 10,
    }

    # when
    result = BlockManifest.model_validate(data)

    # then
    assert result.text == "Count: {{ $parameters.count }}"
    assert result.text_parameters == {"count": "$steps.model.predictions"}
    assert result.text_color == "WHITE"
    assert result.background_opacity == 0.8
    assert result.font_scale == 1.5
    assert result.text_align == "center"
    assert result.position_mode == "relative"
    assert result.anchor == "top_left"


def test_text_display_validation_when_invalid_image_is_given() -> None:
    # given
    data = {
        "type": "roboflow_core/text_display@v1",
        "name": "text_display1",
        "image": "invalid",
        "text": "Hello World",
    }

    # when
    with pytest.raises(ValidationError):
        _ = BlockManifest.model_validate(data)


@pytest.mark.parametrize("selector", ["$inputs.value", "$steps.some_step.value"])
@pytest.mark.parametrize(
    "field_name", ["font_scale", "font_thickness", "padding", "border_radius"]
)
def test_text_display_validation_when_bounded_field_is_linked_to_selector(
    field_name: str, selector: str
) -> None:
    # given
    data = {
        "type": "roboflow_core/text_display@v1",
        "name": "text_display1",
        "image": "$inputs.image",
        "text": "Hello World",
        field_name: selector,
    }

    # when
    result = BlockManifest.model_validate(data)

    # then
    assert getattr(result, field_name) == selector


@pytest.mark.parametrize(
    "field_name, valid_value",
    [
        ("font_scale", 0.1),
        ("font_scale", 10.0),
        ("font_thickness", 1),
        ("font_thickness", 10),
        ("padding", 0),
        ("border_radius", 0),
    ],
)
def test_text_display_validation_when_bounded_field_is_at_limit(
    field_name: str, valid_value: float
) -> None:
    # given
    data = {
        "type": "roboflow_core/text_display@v1",
        "name": "text_display1",
        "image": "$inputs.image",
        "text": "Hello World",
        field_name: valid_value,
    }

    # when
    result = BlockManifest.model_validate(data)

    # then
    assert getattr(result, field_name) == valid_value


@pytest.mark.parametrize("field_name, invalid_value", OUT_OF_RANGE_VALUES)
def test_text_display_validation_when_bounded_field_is_out_of_range(
    field_name: str, invalid_value: float
) -> None:
    # given
    data = {
        "type": "roboflow_core/text_display@v1",
        "name": "text_display1",
        "image": "$inputs.image",
        "text": "Hello World",
        field_name: invalid_value,
    }

    # when
    with pytest.raises(ValidationError):
        _ = BlockManifest.model_validate(data)


def test_text_display_visualization_block_basic() -> None:
    # given
    block = TextDisplayVisualizationBlockV1()

    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=np.zeros((500, 500, 3), dtype=np.uint8),
        ),
        text="Hello World",
        text_parameters={},
        text_parameters_operations={},
        text_color="WHITE",
        background_color="BLACK",
        background_opacity=1.0,
        font_scale=1.0,
        font_thickness=2,
        padding=10,
        text_align="left",
        border_radius=0,
        position_mode="relative",
        position_x=0,
        position_y=0,
        anchor="top_left",
        offset_x=10,
        offset_y=10,
        copy_image=True,
    )

    # then
    assert output is not None
    assert "image" in output
    assert hasattr(output.get("image"), "numpy_image")
    # dimensions of output match input
    assert output.get("image").numpy_image.shape == (500, 500, 3)
    # check if the image is modified (text was drawn)
    assert not np.array_equal(
        output.get("image").numpy_image, np.zeros((500, 500, 3), dtype=np.uint8)
    )


def test_text_display_visualization_block_with_absolute_positioning() -> None:
    # given
    block = TextDisplayVisualizationBlockV1()

    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=np.zeros((500, 500, 3), dtype=np.uint8),
        ),
        text="Positioned Text",
        text_parameters={},
        text_parameters_operations={},
        text_color="WHITE",
        background_color="BLACK",
        background_opacity=1.0,
        font_scale=1.0,
        font_thickness=2,
        padding=10,
        text_align="left",
        border_radius=0,
        position_mode="absolute",
        position_x=100,
        position_y=100,
        anchor="top_left",
        offset_x=0,
        offset_y=0,
        copy_image=True,
    )

    # then
    assert output is not None
    assert "image" in output
    assert output.get("image").numpy_image.shape == (500, 500, 3)


def test_text_display_visualization_block_with_transparent_background() -> None:
    # given
    block = TextDisplayVisualizationBlockV1()

    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=np.zeros((500, 500, 3), dtype=np.uint8),
        ),
        text="No Background",
        text_parameters={},
        text_parameters_operations={},
        text_color="WHITE",
        background_color="transparent",
        background_opacity=1.0,
        font_scale=1.0,
        font_thickness=2,
        padding=10,
        text_align="left",
        border_radius=0,
        position_mode="relative",
        position_x=0,
        position_y=0,
        anchor="center",
        offset_x=0,
        offset_y=0,
        copy_image=True,
    )

    # then
    assert output is not None
    assert "image" in output


def test_text_display_visualization_block_with_multiline_text() -> None:
    # given
    block = TextDisplayVisualizationBlockV1()

    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=np.zeros((500, 500, 3), dtype=np.uint8),
        ),
        text="Line 1\nLine 2\nLine 3",
        text_parameters={},
        text_parameters_operations={},
        text_color="WHITE",
        background_color="BLACK",
        background_opacity=1.0,
        font_scale=1.0,
        font_thickness=2,
        padding=10,
        text_align="center",
        border_radius=5,
        position_mode="relative",
        position_x=0,
        position_y=0,
        anchor="center",
        offset_x=0,
        offset_y=0,
        copy_image=True,
    )

    # then
    assert output is not None
    assert "image" in output


def test_text_display_visualization_block_copy_image_false() -> None:
    # given
    block = TextDisplayVisualizationBlockV1()
    original_image = np.zeros((500, 500, 3), dtype=np.uint8)

    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=original_image,
        ),
        text="Hello",
        text_parameters={},
        text_parameters_operations={},
        text_color="WHITE",
        background_color="BLACK",
        background_opacity=1.0,
        font_scale=1.0,
        font_thickness=2,
        padding=10,
        text_align="left",
        border_radius=0,
        position_mode="relative",
        position_x=0,
        position_y=0,
        anchor="top_left",
        offset_x=10,
        offset_y=10,
        copy_image=False,
    )

    # then
    assert output is not None
    # When copy_image=False, the original image should be modified in place
    assert not np.array_equal(original_image, np.zeros((500, 500, 3), dtype=np.uint8))
    # Output should share memory with the original input array
    assert np.shares_memory(output["image"].numpy_image, original_image)


def test_text_display_visualization_block_copy_image_true() -> None:
    # given
    block = TextDisplayVisualizationBlockV1()
    original_image = np.zeros((500, 500, 3), dtype=np.uint8)

    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=original_image,
        ),
        text="Hello",
        text_parameters={},
        text_parameters_operations={},
        text_color="WHITE",
        background_color="BLACK",
        background_opacity=1.0,
        font_scale=1.0,
        font_thickness=2,
        padding=10,
        text_align="left",
        border_radius=0,
        position_mode="relative",
        position_x=0,
        position_y=0,
        anchor="top_left",
        offset_x=10,
        offset_y=10,
        copy_image=True,
    )

    # then
    assert output is not None
    # When copy_image=True, the original image should NOT be modified
    assert np.array_equal(original_image, np.zeros((500, 500, 3), dtype=np.uint8))
    # Output should NOT share memory with the original input array
    assert not np.shares_memory(output["image"].numpy_image, original_image)


def test_format_text_with_parameters_simple() -> None:
    # given
    text = "Count: {{ $parameters.count }}"
    text_parameters = {"count": 5}
    text_parameters_operations = {}

    # when
    result = format_text_with_parameters(
        text, text_parameters, text_parameters_operations
    )

    # then
    assert result == "Count: 5"


def test_format_text_with_parameters_multiple() -> None:
    # given
    text = "Found {{ $parameters.count }} objects of class {{ $parameters.class_name }}"
    text_parameters = {"count": 3, "class_name": "person"}
    text_parameters_operations = {}

    # when
    result = format_text_with_parameters(
        text, text_parameters, text_parameters_operations
    )

    # then
    assert result == "Found 3 objects of class person"


def test_format_text_with_parameters_missing_parameter() -> None:
    # given
    text = "Value: {{ $parameters.missing }}"
    text_parameters = {}
    text_parameters_operations = {}

    # when
    result = format_text_with_parameters(
        text, text_parameters, text_parameters_operations
    )

    # then
    # Missing parameters should be left as-is
    assert result == "Value: {{ $parameters.missing }}"


def test_format_text_with_parameters_with_operations() -> None:
    # given
    text = "Count: {{ $parameters.items }}"
    text_parameters = {"items": [1, 2, 3, 4, 5]}
    text_parameters_operations = {"items": [SequenceLength(type="SequenceLength")]}

    # when
    result = format_text_with_parameters(
        text, text_parameters, text_parameters_operations
    )

    # then
    assert result == "Count: 5"


def test_format_text_with_no_parameters() -> None:
    # given
    text = "Static text with no parameters"
    text_parameters = {}
    text_parameters_operations = {}

    # when
    result = format_text_with_parameters(
        text, text_parameters, text_parameters_operations
    )

    # then
    assert result == "Static text with no parameters"


@pytest.mark.parametrize(
    "anchor",
    [
        "center",
        "top_left",
        "top_center",
        "top_right",
        "bottom_left",
        "bottom_center",
        "bottom_right",
        "center_left",
        "center_right",
    ],
)
def test_text_display_all_anchor_positions(anchor: str) -> None:
    # given
    block = TextDisplayVisualizationBlockV1()

    # when
    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=np.zeros((500, 500, 3), dtype=np.uint8),
        ),
        text="Test",
        text_parameters={},
        text_parameters_operations={},
        text_color="WHITE",
        background_color="BLACK",
        background_opacity=1.0,
        font_scale=1.0,
        font_thickness=2,
        padding=10,
        text_align="left",
        border_radius=0,
        position_mode="relative",
        position_x=0,
        position_y=0,
        anchor=anchor,
        offset_x=0,
        offset_y=0,
        copy_image=True,
    )

    # then
    assert output is not None
    assert "image" in output


@pytest.mark.parametrize("text_align", ["left", "center", "right"])
def test_text_display_all_alignments(text_align: str) -> None:
    # given
    block = TextDisplayVisualizationBlockV1()

    # when
    output = block.run(
        image=WorkflowImageData(
            parent_metadata=ImageParentMetadata(parent_id="some"),
            numpy_image=np.zeros((500, 500, 3), dtype=np.uint8),
        ),
        text="Line 1\nLonger Line 2",
        text_parameters={},
        text_parameters_operations={},
        text_color="WHITE",
        background_color="BLACK",
        background_opacity=1.0,
        font_scale=1.0,
        font_thickness=2,
        padding=10,
        text_align=text_align,
        border_radius=0,
        position_mode="relative",
        position_x=0,
        position_y=0,
        anchor="center",
        offset_x=0,
        offset_y=0,
        copy_image=True,
    )

    # then
    assert output is not None
    assert "image" in output


@pytest.mark.parametrize(
    "selector, expected_error",
    [
        ("$inputs.value", RuntimeInputError),
        ("$steps.source.output", StepExecutionError),
    ],
)
@pytest.mark.parametrize("field_name, invalid_value", OUT_OF_RANGE_VALUES)
def test_text_display_workflow_when_linked_value_is_out_of_range(
    field_name: str,
    invalid_value: float,
    selector: str,
    expected_error: Type[Exception],
) -> None:
    # given
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    # with copy_image=False the block draws on the input, so a late check would show
    settings = {field_name: selector, "copy_image": False}

    # when
    with pytest.raises(expected_error, match=field_name):
        _ = _run_text_display_workflow(image, settings=settings, value=invalid_value)

    # then
    assert not image.any()


@pytest.mark.parametrize("selector", ["$inputs.value", "$steps.source.output"])
@pytest.mark.parametrize(
    "field_name, linked_value, fixed_value",
    [
        ("font_scale", "2.5", 2.5),
        ("font_thickness", 4.0, 4),
        ("padding", "4", 4),
        ("border_radius", 4.0, 4),
    ],
)
def test_text_display_workflow_when_linked_value_needs_conversion(
    field_name: str, linked_value: Any, fixed_value: float, selector: str
) -> None:
    # given
    image = np.zeros((200, 400, 3), dtype=np.uint8)

    # when
    linked_result = _run_text_display_workflow(
        image, settings={field_name: selector}, value=linked_value
    )
    fixed_result = _run_text_display_workflow(
        image, settings={field_name: fixed_value}, value=None
    )

    # then
    assert fixed_result.any()
    np.testing.assert_array_equal(linked_result, fixed_result)


def _run_text_display_workflow(
    image: np.ndarray, *, settings: dict, value: Any
) -> np.ndarray:
    """Run Text Display with `value` available as an input and as a step output."""
    engine = ExecutionEngine.init(
        workflow_definition={
            "version": "1.0",
            "inputs": [
                {"type": "WorkflowImage", "name": "image"},
                {"type": "WorkflowParameter", "name": "value"},
            ],
            "steps": [
                {
                    "type": "roboflow_core/first_non_empty_or_default@v1",
                    "name": "source",
                    "data": ["$inputs.value"],
                },
                {
                    "type": "roboflow_core/text_display@v1",
                    "name": "text_display",
                    "image": "$inputs.image",
                    "text": "Hello World",
                    "background_color": "BLUE",
                    **settings,
                },
            ],
            "outputs": [
                {
                    "type": "JsonField",
                    "name": "result",
                    "selector": "$steps.text_display.image",
                }
            ],
        },
        init_parameters={},
    )
    try:
        result = engine.run(runtime_parameters={"image": image, "value": value})
    finally:
        engine.close()

    return result[0]["result"].numpy_image
