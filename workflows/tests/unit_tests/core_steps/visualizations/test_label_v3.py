"""Label Visualization v3: labels of oriented detections describe the rotated box.

Runs in both data representations (see ``oriented_inputs``).
"""

from typing import Any, Union
from unittest import mock

import numpy as np
import pytest
import supervision as sv
from roboflow_workflows.core_steps.visualizations.common.label_text import (
    build_detection_labels,
    build_oriented_detection_labels,
)

from roboflow_workflows.core_steps.common.oriented import (
    native_obb_from_inference,
    native_obb_to_tensor,
)
from roboflow_workflows.core_steps.common.tensor_native import (
    TensorNativeDetections,
    TensorNativePrediction,
)
from roboflow_workflows.core_steps.common.utils import (
    attach_parents_coordinates_to_sv_detections,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine

from .oriented_inputs import (
    ALL_KINDS,
    QUADRILATERAL,
    SECOND,
    TENSOR,
    TILTED,
    UPRIGHT_KINDS,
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
    pixels_of,
    quadrilateral,
    run_block,
    run_workflow,
    upright,
    workflow_image,
)

PREVIOUS = "visualizations.label.v2"
CURRENT = "visualizations.label.v3"
TYPE = "roboflow_core/label_visualization@v3"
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
        {"text_position": "CENTER", "text_scale": 0.5, "border_radius": 4},
        {"text_size_mode": "Automatic", "color_axis": "INDEX"},
        {"color_axis": "TRACK", "text_color": "#000000", "text_padding": 3},
    ],
)
def test_label_v3_matches_v2_for_upright_input(kind: str, parameters: dict) -> None:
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
def test_label_v3_matches_v2_for_masks_and_their_center_of_mass(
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
def test_label_v3_texts_describe_the_tilted_box(text: str, expected: list) -> None:
    predictions = oriented()
    untouched = UntouchedInput(predictions)

    assert _texts(predictions, text) == expected
    untouched.check()


def test_label_v3_texts_describe_a_quadrilateral() -> None:
    # Corners (100, 100), (200, 100), (220, 150), (100, 150): their mean is
    # (155, 125); corner 0 -> corner 1 is 100 px and corner 0 -> corner 3 is
    # 50 px long; the shoelace area is 5,500 px².
    assert _texts(quadrilateral(), "Dimensions") == ["155, 125 100x50"]
    assert _texts(quadrilateral(), "Area") == ["5500"]


def test_label_v3_texts_of_two_oriented_boxes_keep_their_order() -> None:
    second = (90.0, 60.0, 60.0, 30.0, -20.0, 0.8, 1, False, "pallet-1", "pallet")

    assert _texts(oriented(TILTED, second), "Dimensions") == [
        "200, 150 120x40",
        "90, 60 60x30",
    ]
    assert _texts(oriented(TILTED, second), "Area") == ["4800", "1800"]


THIRD = (300.0, 220.0, 50.0, 20.0, 10.0, 0.7, 0, True, "forklift-2", "forklift")
# Tracker ids per row (`None`: the row has none) and the labels to draw.
TRACKER_ID_LABELS = [
    ([42, None], ["42", "No Tracker ID"]),
    ([None, 42], ["No Tracker ID", "42"]),
    # 0 is an id.
    ([0, None], ["0", "No Tracker ID"]),
    ([None, 0], ["No Tracker ID", "0"]),
    ([42, 43], ["42", "43"]),
    ([0, 0], ["0", "0"]),
    ([None, None], ["No Tracker ID", "No Tracker ID"]),
    ([42], ["42"]),
    ([None], ["No Tracker ID"]),
    ([1, None, 3], ["1", "No Tracker ID", "3"]),
    ([None, 2, None], ["No Tracker ID", "2", "No Tracker ID"]),
]


def _tracked_payload(tracker_ids: list) -> dict:
    """Oriented detections JSON; a row without a tracker id states none."""
    payload = oriented_payload(*(TILTED, SECOND, THIRD)[: len(tracker_ids)])
    for row, tracker_id in zip(payload["predictions"], tracker_ids):
        if tracker_id is not None:
            row["tracker_id"] = tracker_id
    return payload


def _tracked(tracker_ids: list) -> Union[sv.Detections, TensorNativeDetections]:
    """Build the carrier of the active representation from the JSON."""
    detections = attach_parents_coordinates_to_sv_detections(
        native_obb_from_inference(_tracked_payload(tracker_ids)),
        workflow_image(grey()),
    )
    return native_obb_to_tensor(detections) if TENSOR else detections


class _AnnotatorTexts:
    """Record the labels `sv.LabelAnnotator.annotate` gets, and still draw."""

    def __init__(self) -> None:
        self.calls = []

    def __enter__(self) -> "_AnnotatorTexts":
        annotate, calls = sv.LabelAnnotator.annotate, self.calls

        def spy(annotator: sv.LabelAnnotator, *args: Any, **kwargs: Any) -> np.ndarray:
            calls.append([str(label) for label in kwargs["labels"]])
            return annotate(annotator, *args, **kwargs)

        self._patch = mock.patch.object(sv.LabelAnnotator, "annotate", spy)
        self._patch.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._patch.stop()


@pytest.mark.parametrize("tracker_ids, expected", TRACKER_ID_LABELS)
def test_label_v3_shows_the_tracker_id_of_each_oriented_box(
    tracker_ids: list, expected: list
) -> None:
    predictions = _tracked(tracker_ids)
    untouched = UntouchedInput(predictions)

    with _AnnotatorTexts() as texts:
        _draw(predictions, grey(), text="Tracker Id")

    assert texts.calls == [expected]
    untouched.check()


@pytest.mark.parametrize("tracker_ids, expected", TRACKER_ID_LABELS)
def test_label_v3_shows_the_tracker_id_of_each_oriented_box_in_a_workflow(
    tracker_ids: list, expected: list
) -> None:
    with _AnnotatorTexts() as texts:
        run_workflow(
            step={
                "type": TYPE,
                "image": "$inputs.image",
                "predictions": "$inputs.predictions",
                "text": "Tracker Id",
            },
            predictions_inputs={"predictions": _tracked_payload(tracker_ids)},
            pixels=grey(),
        )

    assert texts.calls == [expected]


def test_label_v3_draws_the_tracker_id_of_a_partly_tracked_oriented_input() -> None:
    def drawn(tracker_ids: list) -> np.ndarray:
        return _draw(_tracked(tracker_ids), grey(), text="Tracker Id")

    with_42, with_43 = drawn([42, None]), drawn([43, None])

    assert not np.array_equal(with_42, with_43)
    assert not np.array_equal(with_42, drawn([None, None]))
    assert not np.array_equal(with_42, drawn([None, 42]))
    assert not np.array_equal(with_42, drawn([42, 43]))
    # The label of the first box alone changed: the second box says the same.
    ys, xs = np.nonzero(changed(with_42, with_43))
    first, second = TILTED[:2], SECOND[:2]
    assert all(
        np.hypot(x - first[0], y - first[1]) < np.hypot(x - second[0], y - second[1])
        for x, y in zip(xs, ys)
    )


@pytest.mark.parametrize("tracker_ids", [[42, None], [None, 42], [0, None], [42, 43]])
def test_label_v3_matches_v2_for_partly_tracked_upright_input_in_a_workflow(
    tracker_ids: list,
) -> None:
    # What v2 draws for such an input is kept, whatever it is.
    payload = _tracked_payload(tracker_ids)
    del payload["class_heading"]
    payload["task_type"] = "object-detection"
    for row in payload["predictions"]:
        x, y, width, height, _ = row.pop("obb")
        del row["heading"]
        row.update(x=x, y=y, width=width, height=height)
    drawn = []
    for version in ("v2", "v3"):
        engine = ExecutionEngine.init(
            workflow_definition={
                "version": "1.0",
                "inputs": [
                    {"type": "WorkflowImage", "name": "image"},
                    {
                        "type": "WorkflowBatchInput",
                        "name": "predictions",
                        "kind": ["object_detection_prediction"],
                    },
                ],
                "steps": [
                    {
                        "type": f"roboflow_core/label_visualization@{version}",
                        "name": "step",
                        "image": "$inputs.image",
                        "predictions": "$inputs.predictions",
                        "text": "Tracker Id",
                    }
                ],
                "outputs": [
                    {
                        "type": "JsonField",
                        "name": "image",
                        "selector": "$steps.step.image",
                    }
                ],
            },
            init_parameters={},
        )
        try:
            with _AnnotatorTexts() as texts:
                [result] = engine.run(
                    runtime_parameters={"image": grey(), "predictions": [payload]}
                )
        finally:
            engine.close()
        drawn.append((texts.calls, result["image"].numpy_image))

    (previous_texts, previous), (current_texts, current) = drawn
    assert current_texts == previous_texts
    assert np.array_equal(current, previous)
    assert not np.array_equal(current, grey())


@pytest.mark.parametrize("text_position", sorted(ANCHORED))
def test_label_v3_anchors_the_label_on_the_tilted_box(text_position: str) -> None:
    output = _draw(oriented(), grey(), text="Class", text_position=text_position)

    box = _label_box(output, grey())
    assert {side: box[side] for side in ANCHORED[text_position]} == ANCHORED[
        text_position
    ]


def test_label_v3_centers_the_label_on_the_tilted_box() -> None:
    output = _draw(oriented(), grey(), text="Class", text_position="CENTER")

    box = _label_box(output, grey())
    assert abs((box["x_min"] + box["x_max"]) / 2 - 200) <= 1
    assert abs((box["y_min"] + box["y_max"]) / 2 - 150) <= 1


def test_label_v3_center_of_mass_needs_a_mask() -> None:
    # As for ordinary detections without a mask.
    with pytest.raises(ValueError, match="CENTER_OF_MASS"):
        _draw(oriented(), grey(), text_position="CENTER_OF_MASS")


@pytest.mark.parametrize("copy_image", [True, False])
def test_label_v3_returns_the_image_for_an_empty_oriented_prediction(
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


def test_label_v3_draws_into_the_input_image_without_a_copy() -> None:
    image = workflow_image(grey())

    result = run_block(
        make_block(block_module(CURRENT)),
        image=image,
        predictions=oriented(),
        copy_image=False,
    )

    assert not np.array_equal(pixels_of(result), grey())
    assert np.array_equal(image.numpy_image, pixels_of(result))


def test_label_v3_runs_in_a_workflow_with_oriented_detections() -> None:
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


def test_label_v3_manifest() -> None:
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
    assert manifest.model_json_schema()["version"] == "v3"


def test_label_v3_siblings_declare_the_same_block() -> None:
    assert_siblings_declare_the_same_block(CURRENT)


def _plain(corners: Union[np.ndarray, list], **data: np.ndarray) -> sv.Detections:
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 4, 2)
    return sv.Detections(
        xyxy=np.concatenate((corners.min(axis=1), corners.max(axis=1)), axis=1),
        class_id=np.zeros(len(corners), dtype=int),
        confidence=np.full(len(corners), 0.5),
        data={"class_name": np.array(["box"] * len(corners)), **data},
    )


def test_oriented_labels_drop_the_fraction_as_upright_labels_do() -> None:
    # 100.9 x 50.9 px around (150.45, 125.45), upright, given as corners.
    corners = [[100.0, 100.0], [200.9, 100.0], [200.9, 150.9], [100.0, 150.9]]
    detections = _plain([corners])

    oriented_labels = build_oriented_detection_labels(
        detections, "Dimensions", [corners]
    )

    assert oriented_labels == ["150, 125 100x50"]
    assert oriented_labels == build_detection_labels(detections, "Dimensions")
    # 100.9 * 50.9 = 5135.81
    assert build_oriented_detection_labels(detections, "Area", [corners]) == ["5135"]


def test_oriented_labels_read_a_side_measured_just_below_a_whole_number() -> None:
    # A 120 x 40 box turned by 30 degrees: the corners are irrational, and the
    # sides computed from them are 119.99999999999999 and 40.00000000000001.
    turn = np.deg2rad(30.0)
    axes = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    local = np.array([[-60, -20], [60, -20], [60, 20], [-60, 20]], dtype=np.float64)
    corners = local @ axes + [200.0, 150.0]

    labels = build_oriented_detection_labels(_plain([corners]), "Dimensions", [corners])

    assert labels == ["200, 150 120x40"]
    assert build_oriented_detection_labels(_plain([corners]), "Area", [corners]) == [
        "4800"
    ]


def test_oriented_labels_of_no_box_are_no_labels() -> None:
    empty = np.empty((0, 4, 2))

    assert build_oriented_detection_labels(_plain(empty), "Dimensions", empty) == []
    assert build_oriented_detection_labels(_plain(empty), "Area", empty) == []


@pytest.mark.parametrize(
    "text", ["Class", "Confidence", "Index", "Tracker Id", "Time In Zone", "note"]
)
def test_oriented_labels_of_other_texts_are_the_ordinary_labels(text: str) -> None:
    detections = _plain([QUADRILATERAL], note=np.array(["checked"]))

    oriented_labels = build_oriented_detection_labels(detections, text, [QUADRILATERAL])

    assert list(oriented_labels) == list(build_detection_labels(detections, text))
