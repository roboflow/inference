"""Palette parameters of every palette painter match the shared definition.

Review finding blocks-pixels-geometry-30: the four palette fields were
copied into 16 painters with nothing comparing the copies.
"""

import importlib

import pytest
from pydantic import BaseModel
from roboflow_workflows.v2.blocks.visualization.annotations import params

_ANNOTATIONS = "roboflow_workflows.v2.blocks.visualization.annotations"
# semantic_segmentation_visualization words its palette fields differently.
_PALETTE_BLOCKS = (
    "bounding_box_visualization.v1",
    "circle_visualization.v1",
    "classification_label_visualization.v1",
    "color_visualization.v1",
    "corner_visualization.v1",
    "crop_visualization.v1",
    "dot_visualization.v1",
    "ellipse_visualization.v1",
    "halo_visualization.v2",
    "label_visualization.v2",
    "mask_visualization.v1",
    "polygon_visualization.v2",
    "rich_label_visualization.v1",
    "trace_visualization.v1",
    "triangle_visualization.v1",
)


class _Shared(BaseModel):
    color_palette: params.ColorPalette = params.color_palette_field()
    palette_size: params.PaletteSize = params.palette_size_field()
    custom_colors: params.CustomColors = params.custom_colors_field()
    color_axis: params.ColorAxis = params.color_axis_field()


def _params_of(module_name: str) -> type:
    module = importlib.import_module(f"{_ANNOTATIONS}.{module_name}")
    blocks = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and value.__module__ == module.__name__
        and hasattr(value, "Params")
    ]
    assert len(blocks) == 1, module_name

    return blocks[0].Params


@pytest.mark.parametrize("module_name", _PALETTE_BLOCKS)
def test_palette_field_schemas_match_shared_definition(module_name: str) -> None:
    # given
    expected = _Shared.model_json_schema()["properties"]
    block_params = _params_of(module_name)

    # when
    actual = block_params.model_json_schema()["properties"]

    # then
    for name in ("color_palette", "palette_size", "custom_colors", "color_axis"):
        assert actual[name] == expected[name], (module_name, name)
        field = block_params.model_fields[name]
        shared = _Shared.model_fields[name]
        assert field.get_default(call_default_factory=True) == shared.get_default(
            call_default_factory=True
        )


def test_shared_fields_are_new_objects_per_call() -> None:
    # when
    first = params.color_palette_field()
    second = params.color_palette_field()

    # then
    assert first is not second


def test_bounding_box_params_keep_field_order_and_palette_validation() -> None:
    # given
    block_params = _params_of("bounding_box_visualization.v1")

    # then
    assert list(block_params.model_fields)[:6] == [
        "image",
        "color_palette",
        "palette_size",
        "custom_colors",
        "color_axis",
        "predictions",
    ]
    with pytest.raises(ValueError):
        block_params(
            image="$inputs.image",
            predictions="$steps.model.predictions",
            palette_size=0,
        )


def test_assignment_checks_only_the_changed_painter_field(monkeypatch):
    from roboflow_workflows.v2.blocks.visualization.annotations.bounding_box_visualization import (
        v1,
    )
    from roboflow_workflows.v2.engine._validation import ParamsValidator

    model = ParamsValidator(v1.BoundingBoxVisualizationBlock.Params).resolved_model
    params = model.model_construct(thickness=1, roundness=0.0)
    seen = []
    monkeypatch.setitem(v1._CHECKS, "thickness", seen.append)
    params.roundness = 0.3
    assert seen == []
    params.thickness = 2
    assert seen == [2]
