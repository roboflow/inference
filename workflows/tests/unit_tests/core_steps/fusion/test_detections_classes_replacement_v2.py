"""Detections Classes Replacement v2: upright input as v1, oriented boxes keep their front."""

import sys
from typing import Any, Optional

import numpy as np
import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.common.oriented import (
    native_corners,
)
from roboflow_workflows.errors import RuntimeInputError

from tests.unit_tests.core_steps._oriented_geometry_writers import (
    CLASS_HEADING,
    HEIGHT,
    ORIENTED_KIND,
    PALLET,
    TENSOR,
    TILTED,
    TILTED_CORNERS,
    WIDTH,
    assert_identical,
    block_module,
    both_manifests,
    carrier,
    checked,
    fixed_uuids,
    header_of,
    input_kinds,
    numbers,
    oriented,
    output_kinds,
    quadrilateral,
    response,
    run_workflow,
    serialized_boxes,
    serialized_rows,
    stored,
    upright,
)
from tests.unit_tests.core_steps._oriented_invariants import assert_native_invariants

V1 = block_module("fusion.detections_classes_replacement.v1")
V2 = block_module("fusion.detections_classes_replacement.v2")


def _single_label(parent_id: str, scores: dict) -> Any:
    """Build a single-label classification of one crop.

    Args:
        parent_id: The id of the detection the crop was made from.
        scores: Confidence per class name, in class id order; empty for a
            classification without predictions.
    """
    names = list(scores)
    if TENSOR:
        import torch

        from inference_models import ClassificationPrediction

        confidence = torch.tensor([list(scores.values())], dtype=torch.float32)
        top = int(confidence.argmax()) if names else 0
        return ClassificationPrediction(
            class_id=torch.tensor([top]),
            confidence=confidence.reshape(1, len(names)),
            images_metadata=[
                {"class_names": dict(enumerate(names)), "parent_id": parent_id}
            ],
        )
    return {
        "top": max(scores, key=scores.get) if names else "",
        "predictions": [
            {"class": name, "class_id": index, "confidence": scores[name]}
            for index, name in enumerate(names)
        ],
        "parent_id": parent_id,
    }


def _multi_label(parent_id: str, scores: dict, predicted: list) -> Any:
    """Build a multi-label classification of one crop."""
    names = list(scores)
    if TENSOR:
        import torch

        from inference_models import MultiLabelClassificationPrediction

        return MultiLabelClassificationPrediction(
            class_ids=torch.tensor([names.index(name) for name in predicted]),
            confidence=torch.tensor(list(scores.values()), dtype=torch.float32),
            image_metadata={
                "class_names": dict(enumerate(names)),
                "parent_id": parent_id,
            },
        )
    return {
        "predicted_classes": predicted,
        "predictions": {
            name: {"class_id": index, "confidence": scores[name]}
            for index, name in enumerate(names)
        },
        "parent_id": parent_id,
    }


def _boxes() -> Any:
    return carrier(
        upright(
            [[10, 20, 110, 220], [150.5, 60.25, 399, 299], [0, 0, 30, 40]],
            class_id=[7, 7, 3],
            class_names=["animal", "animal", "plant"],
        )
    )


def _run(
    detections: Any,
    labels: Optional[list],
    fallback_class_name: Optional[str] = None,
    fallback_class_id: Optional[int] = None,
) -> Any:
    result = V2.DetectionsClassesReplacementBlockV2().run(
        object_detection_predictions=detections,
        classification_predictions=labels,
        fallback_class_name=fallback_class_name,
        fallback_class_id=fallback_class_id,
    )
    return checked(result["predictions"])


# (detections, classification predictions, fallback class name, fallback class id)
UPRIGHT_CASES = {
    "no detections object": lambda: (None, ["a"], None, None),
    "no classification": lambda: (_boxes(), None, None, None),
    "empty classification": lambda: (_boxes(), [], None, None),
    "text per detection": lambda: (_boxes(), ["a", "b", "c"], None, None),
    "text in lists": lambda: (_boxes(), [["a"], [], ["c", "d"]], None, None),
    "text in lists, fallback": lambda: (_boxes(), [["a"], [], ["c"]], "other", 9),
    "fewer texts": lambda: (_boxes(), ["a"], None, None),
    "fewer texts, fallback": lambda: (_boxes(), ["a", None], "other", -1),
    "no text at all": lambda: (_boxes(), [None, None, None], None, None),
    "single-label": lambda: (
        _boxes(),
        [
            _single_label("det-0", {"cat": 0.6, "dog": 0.4}),
            _single_label("det-2", {"cat": 0.2, "dog": 0.8}),
        ],
        None,
        None,
    ),
    "single-label, fallback": lambda: (
        _boxes(),
        [_single_label("det-0", {"cat": 0.6, "dog": 0.4}), _single_label("det-1", {})],
        "other",
        None,
    ),
    "single-label without predictions": lambda: (
        _boxes(),
        [_single_label("det-0", {}), None],
        None,
        None,
    ),
    "multi-label": lambda: (
        _boxes(),
        [
            _multi_label("det-0", {"cat": 0.6, "dog": 0.7}, ["cat", "dog"]),
            _multi_label("det-1", {"cat": 0.2, "dog": 0.1}, []),
            None,
        ],
        None,
        None,
    ),
}


# T2: upright input gives the output of v1.


@pytest.mark.parametrize("case", sorted(UPRIGHT_CASES))
def test_upright_input_gives_the_output_of_v1(case: str) -> None:
    # given
    names = (
        "object_detection_predictions",
        "classification_predictions",
        "fallback_class_name",
        "fallback_class_id",
    )

    # when
    with fixed_uuids():
        expected = V1.DetectionsClassesReplacementBlockV1().run(
            **dict(zip(names, UPRIGHT_CASES[case]()))
        )
    with fixed_uuids():
        result = V2.DetectionsClassesReplacementBlockV2().run(
            **dict(zip(names, UPRIGHT_CASES[case]()))
        )

    # then
    assert_identical(result, expected)


def test_upright_cases_cover_both_empty_and_replaced_outputs() -> None:
    # then: the parity cases above are not all trivially empty
    replaced = _run(*UPRIGHT_CASES["single-label"]())
    assert numbers(replaced.class_id) == [0, 1]
    assert numbers(replaced.confidence) == pytest.approx([0.6, 0.8])
    assert len(_run(*UPRIGHT_CASES["no text at all"]())) == 0


# T3: oriented input.


def test_tilted_box_gets_the_new_class_and_keeps_its_geometry_and_front() -> None:
    # given: a forklift, 120 x 40 px at 30 degrees; forklifts have a front
    source = oriented(TILTED)

    # when
    result = _run(source, ["truck"])

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [TILTED_CORNERS], atol=1e-4)
    np.testing.assert_allclose(
        serialized_boxes(result), [[200.0, 150.0, 120.0, 40.0, 30.0]], atol=1e-9
    )
    (row,) = serialized_rows(result)
    assert (row["class"], row["class_id"], row["heading"]) == ("truck", 0, True)
    assert row["confidence"] == 1.0
    assert row["detection_id"] != "forklift-0" and len(row["detection_id"]) == 36
    # "forklift" has no row any more; "pallet" was not touched; "truck" is new
    assert header_of(result)["class_heading"] == {"pallet": False, "truck": True}
    assert header_of(result)["image_dimensions"] == [HEIGHT, WIDTH]


def test_classification_of_crops_replaces_classes_by_detection_id() -> None:
    # given: the second classifier answer belongs to the first box
    source = oriented(TILTED, PALLET)
    labels = [
        _single_label("pallet-1", {"crate": 0.3, "barrel": 0.7}),
        _multi_label("forklift-0", {"reach truck": 0.9, "stacker": 0.4}, ["stacker"]),
    ]

    # when
    result = _run(source, labels)

    # then: rows stay in their order; each keeps its own front flag
    assert_native_invariants(result)
    rows = serialized_rows(result)
    assert [(row["class"], row["class_id"], row["heading"]) for row in rows] == [
        ("reach truck", 0, True),
        ("barrel", 1, False),
    ]
    assert [row["confidence"] for row in rows] == pytest.approx([0.9, 0.7])
    np.testing.assert_allclose(
        serialized_boxes(result),
        [[200.0, 150.0, 120.0, 40.0, 30.0], [90.0, 60.0, 60.0, 30.0, -20.0]],
        atol=1e-9,
    )
    assert header_of(result)["class_heading"] == {"reach truck": True, "barrel": False}


def test_detection_without_a_class_is_dropped_or_gets_the_fallback() -> None:
    # given
    labels = [_single_label("forklift-0", {"truck": 1.0})]

    # when
    dropped = _run(oriented(TILTED, PALLET), labels)
    kept = _run(oriented(TILTED, PALLET), ["truck"], fallback_class_name="unknown")

    # then
    assert_native_invariants(dropped)
    assert [row["class"] for row in serialized_rows(dropped)] == ["truck"]
    assert header_of(dropped)["class_heading"] == {"pallet": False, "truck": True}
    assert_native_invariants(kept)
    assert [
        (row["class"], row["class_id"], row["confidence"], row["heading"])
        for row in serialized_rows(kept)
    ] == [("truck", 0, 1.0, True), ("unknown", sys.maxsize, 0.0, False)]


def test_one_class_cannot_name_boxes_with_and_without_a_front() -> None:
    # given: a forklift (front) and a pallet (no front)
    source = oriented(TILTED, PALLET)

    # when
    with pytest.raises(RuntimeInputError, match="'thing'"):
        _run(source, ["thing", "thing"])


def test_class_known_without_a_front_cannot_name_a_box_with_one() -> None:
    # given: the model says pallets have no front; the forklift box has one
    source = oriented(TILTED)

    # when
    with pytest.raises(RuntimeInputError, match="'pallet'"):
        _run(source, ["pallet"])


@pytest.mark.parametrize(
    "labels",
    [None, [], [None], [[]]],
    ids=["no batch", "empty batch", "no text", "empty list"],
)
def test_no_class_at_all_gives_an_empty_oriented_prediction(
    labels: Optional[list],
) -> None:
    # when
    result = _run(oriented(TILTED), labels)

    # then: v1 returns a bare empty prediction here, without the header
    assert len(result) == 0
    assert_native_invariants(result)
    assert header_of(result)["class_heading"] == CLASS_HEADING
    assert header_of(result)["image_dimensions"] == [HEIGHT, WIDTH]


def test_classification_without_predictions_gives_an_empty_oriented_prediction() -> (
    None
):
    # when
    result = _run(oriented(TILTED), [_single_label("forklift-0", {})])

    # then
    assert len(result) == 0
    assert_native_invariants(result)


def test_empty_oriented_prediction_stays_an_oriented_prediction() -> None:
    # when
    result = _run(oriented(), [])

    # then
    assert len(result) == 0
    assert_native_invariants(result)


def test_quadrilateral_keeps_its_corners() -> None:
    # given: a trapezoid left by a perspective warp
    corners = [[100.0, 100.0], [200.0, 110.0], [200.0, 150.0], [100.0, 160.0]]

    # when
    result = _run(oriented(quadrilateral(corners)), ["truck"])

    # then
    assert_native_invariants(result)
    np.testing.assert_allclose(native_corners(result), [corners])
    (row,) = serialized_rows(result)
    assert (row["class"], row["geometry_type"]) == ("truck", "quadrilateral")


def test_input_prediction_is_not_modified() -> None:
    # given
    source = oriented(TILTED, PALLET)

    # when
    _run(source, ["truck", "crate"])

    # then
    assert_native_invariants(source)
    assert [str(value) for value in stored(source, "class_name")] == [
        "forklift",
        "pallet",
    ]
    assert [str(value) for value in stored(source, "detection_id")] == [
        "forklift-0",
        "pallet-1",
    ]
    assert header_of(source)["class_heading"] == CLASS_HEADING


# T4: inside a workflow.


def test_block_runs_in_a_workflow_with_oriented_input() -> None:
    # given: one label per detection, one level deeper than the detections
    definition = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": "predictions",
                "kind": [ORIENTED_KIND],
            },
            {
                "type": "WorkflowBatchInput",
                "name": "labels",
                "kind": ["string"],
                "dimensionality": 2,
            },
        ],
        "steps": [
            {
                "type": "roboflow_core/detections_classes_replacement@v2",
                "name": "replace",
                "object_detection_predictions": "$inputs.predictions",
                "classification_predictions": "$inputs.labels",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "result",
                "selector": "$steps.replace.predictions",
            }
        ],
    }

    # when
    (result,) = run_workflow(
        definition,
        {
            "predictions": [response([TILTED, PALLET])],
            "labels": [["reach truck", "crate"]],
        },
    )

    # then
    result = result["result"]
    assert result["task_type"] == "oriented-object-detection"
    assert result["image"] == {"width": WIDTH, "height": HEIGHT}
    assert result["class_heading"] == {"reach truck": True, "crate": False}
    assert [(row["class"], row["heading"]) for row in result["predictions"]] == [
        ("reach truck", True),
        ("crate", False),
    ]
    assert result["predictions"][0]["obb"] == pytest.approx(
        [200.0, 150.0, 120.0, 40.0, np.radians(30)]
    )


# T5: manifest.


def test_manifest_parses_the_new_type_only() -> None:
    # given
    raw = {
        "type": "roboflow_core/detections_classes_replacement@v2",
        "name": "replace",
        "object_detection_predictions": "$steps.model.predictions",
        "classification_predictions": "$steps.classifier.predictions",
    }

    # when
    manifest = V2.BlockManifest.model_validate(raw)

    # then
    assert manifest.type == "roboflow_core/detections_classes_replacement@v2"
    assert manifest.fallback_class_name is None
    for other in (
        "roboflow_core/detections_classes_replacement@v1",
        "DetectionsClassesReplacement",
    ):
        with pytest.raises(ValidationError):
            V2.BlockManifest.model_validate({**raw, "type": other})


def test_manifest_declares_oriented_detections_on_input_and_output() -> None:
    # given
    expected = [
        "object_detection_prediction",
        ORIENTED_KIND,
        "instance_segmentation_prediction",
        "keypoint_detection_prediction",
    ]

    # then: the kinds of v1 in their order, plus the oriented kind
    assert input_kinds(V2.BlockManifest, "object_detection_predictions") == expected
    assert output_kinds(V2.BlockManifest, "predictions") == expected
    assert [o.name for o in V2.BlockManifest.describe_outputs()] == ["predictions"]
    assert input_kinds(V1.BlockManifest, "object_detection_predictions") == [
        kind for kind in expected if kind != ORIENTED_KIND
    ]
    assert input_kinds(V2.BlockManifest, "classification_predictions") == input_kinds(
        V1.BlockManifest, "classification_predictions"
    )
    assert V2.BlockManifest.model_json_schema()["version"] == "v2"
    assert V2.BlockManifest.get_input_dimensionality_offsets() == {
        "object_detection_predictions": 0,
        "classification_predictions": 1,
    }


def test_manifest_is_the_same_in_both_representations() -> None:
    # given
    numpy_manifest, tensor_manifest = both_manifests(
        "fusion.detections_classes_replacement.v2"
    )

    # then
    assert list(numpy_manifest.model_fields) == list(tensor_manifest.model_fields)
    for field in ("object_detection_predictions", "classification_predictions"):
        assert input_kinds(numpy_manifest, field) == input_kinds(tensor_manifest, field)
    assert output_kinds(numpy_manifest, "predictions") == output_kinds(
        tensor_manifest, "predictions"
    )
