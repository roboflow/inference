"""Rich Label Visualization v2: labels of oriented detections describe the rotated box.

Runs in both data representations (see ``oriented_inputs``). The label rules
are those of Label Visualization v3; ``test_label_v3`` also tests the shared
text builder on its own.
"""

from typing import Any, List, Optional, Union
from unittest import mock

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.common.tensor_native import TensorNativePrediction

from .oriented_inputs import (
    ALL_KINDS,
    TENSOR,
    TILTED,
    TRACKER_ID_LABELS,
    UPRIGHT_KINDS,
    DrawnTexts,
    UntouchedInput,
    assert_image_output,
    assert_siblings_declare_the_same_block,
    block_module,
    changed,
    empty_oriented,
    grey,
    input_kinds,
    make_block,
    noise,
    oriented,
    oriented_payload,
    partly_tracked_upright,
    pixels_of,
    quadrilateral,
    run_block,
    run_workflow,
    tracked,
    tracked_payload,
    upright,
    workflow_image,
)

PREVIOUS = "visualizations.rich_label.v1"
CURRENT = "visualizations.rich_label.v2"
LABEL_V3 = "visualizations.label.v3"
TYPE = "roboflow_core/rich_label_visualization@v2"
# Every drawing test needs the approved fonts.
pytestmark = pytest.mark.usefixtures("bundled_fonts")
TEXTS = [
    "Class",
    "Confidence",
    "Class and Confidence",
    "Index",
    "Dimensions",
    "Area",
    "Area (mask)",
    "Area (converted)",
    "Tracker Id",
    "Time In Zone",
    "detection_id",
]
# Where the label box touches its anchor, by hand, for the tilted box. The
# anchor is the corner of the rotated box that is up and left on screen, and
# so on; supervision truncates it to a whole pixel. Each entry: the side of
# the label box (`x_min`, `x_max`, `y_min`, `y_max`) and its coordinate.
ANCHORED = {
    "TOP_LEFT": {"x_min": 158, "y_max": 102},  # corner 0
    "TOP_RIGHT": {"x_max": 261, "y_max": 162},  # corner 1
    "BOTTOM_RIGHT": {"x_max": 241, "y_min": 197},  # corner 2
    "BOTTOM_LEFT": {"x_min": 138, "y_min": 137},  # corner 3
    "CENTER_LEFT": {"x_max": 148},  # middle of the side corner 3 -> corner 0
}


def _label_box(output: np.ndarray, source: np.ndarray) -> dict:
    ys, xs = np.nonzero(changed(output, source))
    return {
        "x_min": int(xs.min()),
        "x_max": int(xs.max()),
        "y_min": int(ys.min()),
        "y_max": int(ys.max()),
    }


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


def _texts(
    predictions: Union[sv.Detections, TensorNativePrediction], text: str
) -> list:
    """Run the block and return the label texts it drew."""
    module, recorded = block_module(CURRENT), []
    build = module.build_oriented_detection_labels

    def spy(*args: Any, **kwargs: Any) -> Any:
        labels = build(*args, **kwargs)
        recorded.append([str(label) for label in labels])
        return labels

    with mock.patch.object(module, "build_oriented_detection_labels", spy):
        _draw(predictions, grey(), text=text)
    assert len(recorded) == 1
    return recorded[0]


@pytest.mark.parametrize("kind", UPRIGHT_KINDS)
@pytest.mark.parametrize(
    "parameters",
    [{"text": text} for text in TEXTS]
    + [
        {"text_position": "CENTER", "font_size": 9, "border_radius": 4},
        {"font_family": "Noto Sans", "max_line_length": 4},
        {"text_size_mode": "Automatic", "color_axis": "INDEX"},
        {"color_axis": "TRACK", "text_color": "#000000", "text_padding": 3},
    ],
)
def test_rich_label_v2_matches_v1_for_upright_input(
    kind: str, parameters: dict
) -> None:
    outputs = []
    for path in (PREVIOUS, CURRENT):
        outputs.append(
            pixels_of(
                run_block(
                    make_block(block_module(path)),
                    image=workflow_image(noise()),
                    predictions=upright(kind),
                    copy_image=True,
                    **parameters,
                )
            )
        )

    assert np.array_equal(outputs[1], outputs[0])
    if kind != "empty":
        assert not np.array_equal(outputs[1], noise())


@pytest.mark.parametrize("copy_image", [True, False])
def test_rich_label_v2_matches_v1_for_masks_and_their_center_of_mass(
    copy_image: bool,
) -> None:
    outputs = []
    for path in (PREVIOUS, CURRENT):
        image = workflow_image(noise())
        result = run_block(
            make_block(block_module(path)),
            image=image,
            predictions=upright("instance_segmentation"),
            copy_image=copy_image,
            text="Area",
            text_position="CENTER_OF_MASS",
        )
        outputs.append((pixels_of(result), image.numpy_image))

    (previous, previous_input), (current, current_input) = outputs
    assert np.array_equal(current, previous)
    assert np.array_equal(current_input, previous_input)
    assert not np.array_equal(current, noise())


@pytest.mark.parametrize(
    "text, expected",
    [
        # 120 x 40 px around (200, 150); the upright bounds are 123 x 94 px.
        ("Dimensions", ["200, 150 120x40"]),
        # 120 * 40; the upright bounds cover 11,728 px².
        ("Area", ["4800"]),
        ("Class", ["forklift"]),
        ("Confidence", ["0.90"]),
        ("Class and Confidence", ["forklift 0.90"]),
        ("Index", ["0"]),
    ],
)
def test_rich_label_v2_texts_describe_the_tilted_box(text: str, expected: list) -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)

    assert _texts(predictions, text) == expected
    untouched.check()


def test_rich_label_v2_texts_describe_a_quadrilateral() -> None:
    # Corners (100, 100), (200, 100), (220, 150), (100, 150): their mean is
    # (155, 125); corner 0 -> corner 1 is 100 px and corner 0 -> corner 3 is
    # 50 px long; the shoelace area is 5,500 px².
    assert _texts(quadrilateral(), "Dimensions") == ["155, 125 100x50"]
    assert _texts(quadrilateral(), "Area") == ["5500"]


def test_rich_label_v2_texts_of_two_oriented_boxes_keep_their_order() -> None:
    second = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-1", "pallet")

    assert _texts(oriented(TILTED, second), "Dimensions") == [
        "200, 150 120x40",
        "90, 60 60x30",
    ]
    assert _texts(oriented(TILTED, second), "Area") == ["4800", "1800"]


@pytest.mark.parametrize("tracker_ids, own, all_or_none", TRACKER_ID_LABELS)
def test_rich_label_v2_shows_the_tracker_id_of_each_oriented_box(
    tracker_ids: List[Optional[int]], own: List[str], all_or_none: List[str]
) -> None:
    predictions = tracked(tracker_ids)
    untouched = UntouchedInput(predictions)

    with DrawnTexts(sv.RichLabelAnnotator) as texts:
        _draw(predictions, grey(), text="Tracker Id")

    # A NumPy carrier has tracker ids in every row or in none.
    assert texts.calls == [own if TENSOR else all_or_none]
    untouched.check()


@pytest.mark.parametrize("tracker_ids, own, all_or_none", TRACKER_ID_LABELS)
def test_rich_label_v2_shows_the_tracker_ids_label_v3_shows(
    tracker_ids: List[Optional[int]], own: List[str], all_or_none: List[str]
) -> None:
    with DrawnTexts(sv.RichLabelAnnotator) as rich_texts:
        _draw(tracked(tracker_ids), grey(), text="Tracker Id")
    with DrawnTexts(sv.LabelAnnotator) as texts:
        run_block(
            make_block(block_module(LABEL_V3)),
            image=workflow_image(grey()),
            predictions=tracked(tracker_ids),
            copy_image=True,
            text="Tracker Id",
        )

    assert len(texts.calls) == 1
    assert rich_texts.calls == texts.calls


@pytest.mark.parametrize("tracker_ids, own, all_or_none", TRACKER_ID_LABELS)
def test_rich_label_v2_shows_the_tracker_ids_of_a_workflow_input(
    tracker_ids: List[Optional[int]], own: List[str], all_or_none: List[str]
) -> None:
    with DrawnTexts(sv.RichLabelAnnotator) as texts:
        run_workflow(
            step={
                "type": TYPE,
                "image": "$inputs.image",
                "predictions": "$inputs.predictions",
                "text": "Tracker Id",
            },
            predictions_inputs={"predictions": tracked_payload(tracker_ids)},
            pixels=grey(),
        )

    # A Workflow input that states a tracker id in some rows only is read
    # without tracker ids, in both data representations.
    assert texts.calls == [all_or_none]


@pytest.mark.skipif(
    not TENSOR, reason="only a tensor carrier holds a tracker id in some rows"
)
def test_rich_label_v2_draws_the_tracker_id_of_a_partly_tracked_oriented_input() -> (
    None
):
    def drawn(tracker_ids: List[Optional[int]]) -> np.ndarray:
        return _draw(tracked(tracker_ids), grey(), text="Tracker Id")

    with_42 = drawn([42, None])

    assert not np.array_equal(with_42, drawn([43, None]))
    assert not np.array_equal(with_42, drawn([None, None]))
    assert not np.array_equal(with_42, drawn([None, 42]))
    assert not np.array_equal(with_42, drawn([42, 43]))


@pytest.mark.skipif(
    not TENSOR, reason="only a tensor carrier holds a tracker id in some rows"
)
@pytest.mark.parametrize(
    "tracker_ids", [[5, None, 7], [None, 6, None], [0, None, None], [None, None, None]]
)
def test_rich_label_v2_matches_v1_for_partly_tracked_upright_input(
    tracker_ids: List[Optional[int]],
) -> None:
    # What v1 draws for such an input is kept: no row shows a tracker id.
    drawn = []
    for path in (PREVIOUS, CURRENT):
        with DrawnTexts(sv.RichLabelAnnotator) as texts:
            result = run_block(
                make_block(block_module(path)),
                image=workflow_image(noise()),
                predictions=partly_tracked_upright(tracker_ids),
                copy_image=True,
                text="Tracker Id",
            )
        drawn.append((texts.calls, pixels_of(result)))

    (previous_texts, previous), (current_texts, current) = drawn
    assert previous_texts == [["No Tracker ID"] * 3]
    assert current_texts == previous_texts
    assert np.array_equal(current, previous)
    assert not np.array_equal(current, noise())


@pytest.mark.parametrize("text_position", sorted(ANCHORED))
def test_rich_label_v2_anchors_the_label_on_the_tilted_box(text_position: str) -> None:
    output = _draw(oriented(), grey(), text="Class", text_position=text_position)

    box = _label_box(output, grey())
    assert {side: box[side] for side in ANCHORED[text_position]} == ANCHORED[
        text_position
    ]


def test_rich_label_v2_centers_the_label_on_the_tilted_box() -> None:
    output = _draw(oriented(), grey(), text="Class", text_position="CENTER")

    box = _label_box(output, grey())
    assert abs((box["x_min"] + box["x_max"]) / 2 - 200) <= 1
    assert abs((box["y_min"] + box["y_max"]) / 2 - 150) <= 1


def test_rich_label_v2_center_of_mass_needs_a_mask() -> None:
    # As for ordinary detections without a mask.
    with pytest.raises(ValueError, match="CENTER_OF_MASS"):
        _draw(oriented(), grey(), text_position="CENTER_OF_MASS")


@pytest.mark.parametrize("copy_image", [True, False])
def test_rich_label_v2_returns_the_image_for_an_empty_oriented_prediction(
    copy_image: bool,
) -> None:
    predictions = empty_oriented()
    untouched = UntouchedInput(predictions)

    result = run_block(
        make_block(block_module(CURRENT)),
        image=workflow_image(noise()),
        predictions=predictions,
        copy_image=copy_image,
        text="Dimensions",
    )

    assert np.array_equal(pixels_of(result), noise())
    untouched.check()


def test_rich_label_v2_draws_into_the_input_image_without_a_copy() -> None:
    image = workflow_image(grey())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=False,
    )

    assert not np.array_equal(pixels_of(result), grey())
    assert np.array_equal(image.numpy_image, pixels_of(result))


def test_rich_label_v2_runs_in_a_workflow_with_oriented_detections() -> None:
    output = run_workflow(
        step={
            "type": TYPE,
            "image": "$inputs.image",
            "predictions": "$inputs.predictions",
            "text": "Dimensions",
            "text_position": "TOP_LEFT",
        },
        predictions_inputs={"predictions": oriented_payload(TILTED)},
        pixels=grey(),
    )

    box = _label_box(output, grey())
    assert (box["x_min"], box["y_max"]) == (158, 102)


def test_rich_label_v2_manifest() -> None:
    manifest = make_block(block_module(CURRENT)).get_manifest()

    parsed = manifest.model_validate(
        {
            "type": TYPE,
            "name": "labels",
            "images": "$inputs.image",
            "predictions": "$steps.model.predictions",
        }
    )

    assert parsed.type == TYPE
    assert (parsed.text, parsed.text_position) == ("Class", "TOP_LEFT")
    assert input_kinds(manifest) == ALL_KINDS
    assert_image_output(manifest)
    assert parsed.font_family == "Geist Mono" and parsed.font_size == 14
    assert manifest.model_json_schema()["version"] == "v2"


def test_rich_label_v2_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT)
