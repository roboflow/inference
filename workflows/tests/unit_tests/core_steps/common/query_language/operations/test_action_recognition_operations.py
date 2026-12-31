from typing import Any, List

import pytest
from roboflow_workflows.core_steps.common.query_language.entities.enums import (
    ActionRecognitionPredictionProperty,
    ActionRecognitionProperty,
)
from roboflow_workflows.core_steps.common.query_language.entities.operations import (
    StatementGroup,
)
from roboflow_workflows.core_steps.common.query_language.errors import (
    InvalidInputTypeError,
)
from roboflow_workflows.core_steps.common.query_language.evaluation_engine.core import (
    build_eval_function,
)
from roboflow_workflows.core_steps.common.query_language.operations.action_recognition.base import (
    extract_action_recognition_predictions_property,
    extract_action_recognition_property,
)
from roboflow_workflows.core_steps.common.query_language.operations.core import (
    execute_operations,
)
from roboflow_workflows.core_steps.formatters.property_definition.v1 import (
    BlockManifest,
)
from roboflow_workflows.execution_engine.core import ExecutionEngine
from roboflow_workflows.execution_engine.entities.base import (
    ActionRecognitionPrediction,
    ActionRecognitionResult,
)


def _extract(field: str) -> dict:
    return {"type": "ActionRecognitionPropertyExtract", "property_name": field}


def _extract_each(field: str) -> dict:
    return {
        "type": "ActionRecognitionPredictionsPropertyExtract",
        "property_name": field,
    }


def _fall_and_walk() -> List[ActionRecognitionPrediction]:
    fall = ActionRecognitionPrediction(
        class_name="fall",
        class_id=2,
        start_frame_idx=10,
        end_frame_idx=14,
        confidence=0.9,
    )
    walk = ActionRecognitionPrediction(
        class_name="walk", class_id=0, start_frame_idx=15, end_frame_idx=30
    )

    return [fall, walk]


def test_catalog_offers_sequence_length_for_the_timeline() -> None:
    definitions = BlockManifest.model_json_schema()["$defs"]
    extractor = definitions["ActionRecognitionPropertyExtract"]
    field_kinds = extractor["output_kind_by_property"]
    length_inputs = {kind.name for kind in definitions["SequenceLength"]["input_kind"]}

    assert field_kinds.keys() == set(definitions["ActionRecognitionProperty"]["enum"])
    assert {
        field
        for field, kinds in field_kinds.items()
        if length_inputs.intersection(kinds)
    } == {"timeline"}
    assert length_inputs.intersection(kind.name for kind in extractor["output_kind"])


def test_property_definition_extracts_action_recognition_result_fields() -> None:
    fields = ["timeline", "analyzed_from_frame", "analyzed_until_frame", "error_status"]
    workflow = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowBatchInput",
                "name": "results",
                "kind": ["action_recognition_result"],
            }
        ],
        "steps": [
            {
                "type": "roboflow_core/property_definition@v1",
                "name": f"extract_{field}",
                "data": "$inputs.results",
                "operations": [_extract(field)],
            }
            for field in fields
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": field,
                "selector": f"$steps.extract_{field}.output",
            }
            for field in fields
        ],
    }
    walk = {"class": "walk", "class_id": 0, "start_frame_idx": 14, "end_frame_idx": 18}
    completed = {
        "timeline": [walk],
        "analyzed_from_frame": 12,
        "analyzed_until_frame": 21,
        "error_status": "A later window was skipped.",
    }
    warmup = {
        "timeline": [],
        "analyzed_from_frame": None,
        "analyzed_until_frame": None,
        "error_status": "",
    }

    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        outputs = engine.run(
            runtime_parameters={"results": [warmup, completed]}, serialize_results=True
        )
    finally:
        engine.close()

    assert outputs == [warmup, completed]


def test_scalar_action_result_gates_counting_a_batch_of_timelines() -> None:
    workflow = {
        "version": "1.0",
        "inputs": [
            {
                "type": "WorkflowParameter",
                "name": "progress",
                "kind": ["action_recognition_result"],
            },
            {
                "type": "WorkflowBatchInput",
                "name": "results",
                "kind": ["action_recognition_result"],
            },
        ],
        "steps": [
            {
                "type": "roboflow_core/continue_if@v1",
                "name": "gate",
                "evaluation_parameters": {"progress": "$inputs.progress"},
                "condition_statement": {
                    "type": "StatementGroup",
                    "statements": [
                        {
                            "type": "BinaryStatement",
                            "left_operand": {
                                "type": "DynamicOperand",
                                "operand_name": "progress",
                                "operations": [_extract("analyzed_until_frame")],
                            },
                            "comparator": {"type": "(Number) >"},
                            "right_operand": {"type": "StaticOperand", "value": 4},
                        }
                    ],
                },
                "next_steps": ["$steps.count"],
            },
            {
                "type": "roboflow_core/property_definition@v1",
                "name": "count",
                "data": "$inputs.results",
                "operations": [_extract("timeline"), {"type": "SequenceLength"}],
            },
        ],
        "outputs": [
            {"type": "JsonField", "name": "count", "selector": "$steps.count.output"}
        ],
    }
    walk = {"class": "walk", "class_id": 0, "start_frame_idx": 2, "end_frame_idx": 4}
    inputs = {
        "progress": {
            "timeline": [],
            "analyzed_from_frame": 1,
            "analyzed_until_frame": 4,
        },
        "results": [{"timeline": []}, {"timeline": [walk]}],
    }
    engine = ExecutionEngine.init(workflow_definition=workflow)
    try:
        assert engine.run(runtime_parameters=inputs) == [
            {"count": None},
            {"count": None},
        ]
        inputs["progress"]["analyzed_until_frame"] = 5
        assert engine.run(runtime_parameters=inputs) == [{"count": 0}, {"count": 1}]
    finally:
        engine.close()


def test_scalar_extraction_validates_the_whole_result() -> None:
    with pytest.raises(InvalidInputTypeError):
        extract_action_recognition_property(
            {"timeline": "invalid", "error_status": ""},
            property_name=ActionRecognitionProperty.ERROR_STATUS,
            execution_context="condition",
        )


@pytest.mark.parametrize(
    ("field", "expected"), [("analyzed_from_frame", 0), ("analyzed_until_frame", 20)]
)
def test_round_frame_bounds_during_warmup_and_after_analysis(
    field: str, expected: int
) -> None:
    warmup = {"timeline": [], "analyzed_from_frame": None, "analyzed_until_frame": None}
    completed = {"timeline": [], "analyzed_from_frame": 0, "analyzed_until_frame": 23}
    operations = [_extract(field), {"type": "NumberRound", "decimal_digits": -1}]

    assert execute_operations(value=warmup, operations=operations) is None
    assert execute_operations(value=completed, operations=operations) == expected
    assert execute_operations(
        value=[warmup, completed],
        operations=[{"type": "SequenceApply", "operations": operations}],
    ) == [None, expected]


def test_catalog_offers_range_extraction_after_the_timeline() -> None:
    definitions = BlockManifest.model_json_schema()["$defs"]
    timeline_kinds = definitions["ActionRecognitionPropertyExtract"][
        "output_kind_by_property"
    ]["timeline"]
    extractor = definitions["ActionRecognitionPredictionsPropertyExtract"]
    extractor_inputs = {kind.name for kind in extractor["input_kind"]}

    assert "action_recognition_prediction" in extractor_inputs
    assert extractor_inputs.intersection(timeline_kinds)
    assert {kind.name for kind in extractor["output_kind"]} == {"list_of_values"}
    assert set(definitions["ActionRecognitionPredictionProperty"]["enum"]) == {
        "class_name",
        "class_id",
        "start_frame_idx",
        "end_frame_idx",
        "confidence",
    }


def test_action_dictionaries_preserve_order_and_optional_scores() -> None:
    operations = [{"type": "ActionRecognitionPredictionsToDictionaries"}]
    expected = [
        {
            "class": "fall",
            "class_id": 2,
            "start_frame_idx": 10,
            "end_frame_idx": 14,
            "confidence": 0.9,
        },
        {"class": "walk", "class_id": 0, "start_frame_idx": 15, "end_frame_idx": 30},
    ]

    assert execute_operations(value=_fall_and_walk(), operations=operations) == expected
    assert execute_operations(value=expected, operations=operations) == expected
    assert execute_operations(value=[], operations=operations) == []


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("class_name", ["fall", "walk"]),
        ("class_id", [2, 0]),
        ("start_frame_idx", [10, 15]),
        ("end_frame_idx", [14, 30]),
        ("confidence", [0.9, None]),
    ],
)
def test_range_extraction_reads_each_entity_in_order(
    field: str, expected: List[Any]
) -> None:
    # given
    predictions = _fall_and_walk()

    # when
    result = execute_operations(value=predictions, operations=[_extract_each(field)])

    # then
    assert result == expected


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("class_name", ["fall", "walk"]),
        ("class_id", [2, 0]),
        ("start_frame_idx", [10, 15]),
        ("end_frame_idx", [14, 30]),
        ("confidence", [0.9, None]),
    ],
)
def test_range_extraction_reads_each_serialized_range_in_order(
    field: str, expected: List[Any]
) -> None:
    # given
    serialized = [
        {
            "class": "fall",
            "class_id": 2,
            "start_frame_idx": 10,
            "end_frame_idx": 14,
            "confidence": 0.9,
        },
        {"class": "walk", "class_id": 0, "start_frame_idx": 15, "end_frame_idx": 30},
    ]

    # when
    result = execute_operations(value=serialized, operations=[_extract_each(field)])

    # then
    assert result == expected


@pytest.mark.parametrize(
    "field", [p.value for p in ActionRecognitionPredictionProperty]
)
def test_range_extraction_of_an_empty_list_is_empty(field: str) -> None:
    # when
    result = execute_operations(value=[], operations=[_extract_each(field)])

    # then
    assert result == []


def test_range_extraction_reports_none_confidence_for_an_unscored_range() -> None:
    # given
    unscored = ActionRecognitionPrediction(
        **{"class": "sit", "class_id": -1, "start_frame_idx": 3, "end_frame_idx": 5}
    )

    # when
    result = extract_action_recognition_predictions_property(
        [unscored],
        property_name=ActionRecognitionPredictionProperty.CONFIDENCE,
        execution_context="condition",
    )

    # then
    assert result == [None]


@pytest.mark.parametrize(
    "value",
    [
        {"class": "fall", "class_id": 2, "start_frame_idx": 1, "end_frame_idx": 2},
        "fall",
        None,
        ["fall"],
        [{"class": "fall", "class_id": 2}],
        [{"class": "fall", "class_id": 2, "start_frame_idx": "x", "end_frame_idx": 2}],
    ],
)
@pytest.mark.parametrize(
    "operation",
    [
        _extract_each("class_name"),
        {"type": "ActionRecognitionPredictionsToDictionaries"},
    ],
)
def test_range_operations_reject_invalid_ranges(value: Any, operation: dict) -> None:
    with pytest.raises(InvalidInputTypeError):
        execute_operations(value=value, operations=[operation])


def test_range_extraction_reads_class_names_from_a_result_timeline() -> None:
    # given
    result = ActionRecognitionResult(
        timeline=_fall_and_walk(), analyzed_from_frame=0, analyzed_until_frame=30
    )
    operations = [_extract("timeline"), _extract_each("class_name")]

    # when
    class_names = execute_operations(value=result, operations=operations)

    # then
    assert class_names == ["fall", "walk"]


@pytest.mark.parametrize(
    ("predictions", "expected"), [(_fall_and_walk(), True), ([], False)]
)
def test_continue_if_matches_a_class_among_extracted_ranges(
    predictions: List[ActionRecognitionPrediction], expected: bool
) -> None:
    # given
    condition = StatementGroup.model_validate(
        {
            "type": "StatementGroup",
            "statements": [
                {
                    "type": "BinaryStatement",
                    "left_operand": {
                        "type": "DynamicOperand",
                        "operand_name": "actions",
                        "operations": [_extract_each("class_name")],
                    },
                    "comparator": {"type": "any in (Sequence)"},
                    "right_operand": {"type": "StaticOperand", "value": ["fall"]},
                }
            ],
        }
    )
    evaluation_function = build_eval_function(definition=condition)

    # when
    result = evaluation_function({"actions": predictions})

    # then
    assert result is expected
