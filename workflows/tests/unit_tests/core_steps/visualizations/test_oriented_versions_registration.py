"""Registration of the block versions that accept oriented detections.

The loader offers the new versions next to the previous ones in both data
representations, and Oriented Box Visualization is deprecated but still works.
"""

import typing

import numpy as np
import pytest
from roboflow_workflows.core_steps.common.oriented import (
    annotate_native_obb,
    native_obb_to_sv,
)
from roboflow_workflows.core_steps.loader import load_blocks
from roboflow_workflows.core_steps.models.roboflow.oriented_object_detection.v1 import (
    NativeOBBVisualizationBlockV1,
    NativeOBBVisualizationManifest,
)

from .oriented_inputs import (
    TENSOR,
    block_module,
    empty_oriented,
    grey,
    make_block,
    oriented,
    pixels_of,
    workflow_image,
)

# New version -> the previous version it stands next to: (type, module path).
VERSIONS = {
    "roboflow_core/bounding_box_visualization@v2": (
        "roboflow_core/bounding_box_visualization@v1",
        "visualizations.bounding_box.v2",
    ),
    "roboflow_core/color_visualization@v2": (
        "roboflow_core/color_visualization@v1",
        "visualizations.color.v2",
    ),
    "roboflow_core/corner_visualization@v2": (
        "roboflow_core/corner_visualization@v1",
        "visualizations.corner.v2",
    ),
    "roboflow_core/blur_visualization@v2": (
        "roboflow_core/blur_visualization@v1",
        "visualizations.blur.v2",
    ),
    "roboflow_core/pixelate_visualization@v2": (
        "roboflow_core/pixelate_visualization@v1",
        "visualizations.pixelate.v2",
    ),
    "roboflow_core/background_color_visualization@v2": (
        "roboflow_core/background_color_visualization@v1",
        "visualizations.background_color.v2",
    ),
    "roboflow_core/model_comparison_visualization@v2": (
        "roboflow_core/model_comparison_visualization@v1",
        "visualizations.model_comparison.v2",
    ),
    "roboflow_core/label_visualization@v3": (
        "roboflow_core/label_visualization@v2",
        "visualizations.label.v3",
    ),
    "roboflow_core/rich_label_visualization@v2": (
        "roboflow_core/rich_label_visualization@v1",
        "visualizations.rich_label.v2",
    ),
    "roboflow_core/stability_ai_inpainting@v2": (
        "roboflow_core/stability_ai_inpainting@v1",
        "models.foundation.stability_ai.inpainting.v2",
    ),
}


def _registered() -> dict:
    """Map every type identifier and alias to the block class the loader offers."""
    registered = {}
    for block in load_blocks():
        annotation = block.get_manifest().model_fields["type"].annotation
        for identifier in typing.get_args(annotation):
            registered[identifier] = block
    return registered


@pytest.mark.parametrize("new_type", sorted(VERSIONS))
def test_new_version_is_registered_next_to_the_previous_one(new_type: str) -> None:
    previous_type, path = VERSIONS[new_type]
    registered = _registered()

    assert previous_type in registered
    assert new_type in registered
    assert registered[new_type] is not registered[previous_type]
    # The loader offers the sibling of the active data representation.
    module = block_module(path)
    assert registered[new_type] is type(make_block(module))
    assert registered[new_type].__module__.endswith("_tensor") is TENSOR


@pytest.mark.parametrize(
    "alias",
    [
        "BoundingBoxVisualization",
        "ColorVisualization",
        "CornerVisualization",
        "BlurVisualization",
        "PixelateVisualization",
        "BackgroundColorVisualization",
    ],
)
def test_aliases_still_select_the_first_version(alias: str) -> None:
    manifest = _registered()[alias].get_manifest()

    assert manifest.model_json_schema()["version"] == "v1"


def test_oriented_box_visualization_is_deprecated_in_favor_of_bounding_box() -> None:
    schema = NativeOBBVisualizationManifest.model_json_schema()

    assert schema["deprecated"] is True
    assert "bounding_box_visualization.md" in schema["deprecation_message"]
    assert schema["name"] == "Oriented Box Visualization"
    # Still offered: existing workflows keep running.
    registered = _registered()
    assert (
        registered["roboflow_core/oriented_box_visualization@v1"]
        is NativeOBBVisualizationBlockV1
    )


def test_oriented_box_visualization_still_draws_what_it_drew() -> None:
    predictions = oriented()
    expected = annotate_native_obb(grey(), native_obb_to_sv(predictions), thickness=2)

    result = NativeOBBVisualizationBlockV1().run(workflow_image(grey()), predictions, 2)

    assert np.array_equal(pixels_of(result), expected)
    assert not np.array_equal(expected, grey())
    # Outline (251, 81, 163) and front edge (51, 182, 255), in BGR.
    assert pixels_of(result)[132, 210].tolist() == [251, 81, 163]
    assert pixels_of(result)[180, 251].tolist() == [51, 182, 255]


def test_oriented_box_visualization_still_returns_the_image_when_empty() -> None:
    result = NativeOBBVisualizationBlockV1().run(
        workflow_image(grey()), empty_oriented(), 2
    )

    assert np.array_equal(pixels_of(result), grey())
