import json

import pytest
from pydantic import ValidationError
from roboflow_workflows.core_steps.formatters.json_parser.v1 import JSONParserBlockV1
from roboflow_workflows.core_steps.formatters.json_parser.v2 import (
    BlockManifest,
    JSONParserBlockV2,
)
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.entities.types import BOOLEAN_KIND


def test_parsing_manifest_when_input_is_valid() -> None:
    # given
    raw_manifest = {
        "name": "parser",
        "type": "roboflow_core/json_parser@v2",
        "raw_json": "$steps.some.a",
        "expected_fields": ["a", "b"],
    }

    # when
    result = BlockManifest.model_validate(raw_manifest)

    # then
    assert result.get_actual_outputs() == [
        OutputDefinition(name="error_status", kind=[BOOLEAN_KIND]),
        OutputDefinition(name="a"),
        OutputDefinition(name="b"),
    ]


def test_parsing_manifest_when_reserved_field_is_expected() -> None:
    # given
    raw_manifest = {
        "name": "parser",
        "type": "roboflow_core/json_parser@v2",
        "raw_json": "$steps.some.a",
        "expected_fields": ["a", "error_status"],
    }

    # when
    with pytest.raises(ValidationError):
        _ = BlockManifest.model_validate(raw_manifest)


@pytest.mark.parametrize(
    "raw_json",
    [
        '{"a": "1", "b": "2"}',
        '{"a": "1"}',
        '```json\n{"a": "1", "b": "2"}\n```',
        'Result:\n```JSON\n{"a": "1", "b": "2"}\n```\nDone.',
        '```json\n{"a": "1", "b": "2"}\n```\n```json\n{"a": "3", "b": "4"}\n```',
        '{"a": "```{}```", "b": "2"}',
    ],
)
def test_block_run_when_v1_reads_the_answer(raw_json: str) -> None:
    # given
    expected_fields = ["a", "b"]
    expected = JSONParserBlockV1().run(
        raw_json=raw_json, expected_fields=expected_fields
    )

    # when
    result = JSONParserBlockV2().run(raw_json=raw_json, expected_fields=expected_fields)

    # then
    assert expected["a"] is not None
    assert result == expected


@pytest.mark.parametrize(
    "template",
    [
        "```\n{answer}\n```",
        "```javascript\n{answer}\n```",
        "```json\n{answer}",
        "{answer}\n```",
        "Here is the result:\n{answer}",
        "{answer}\nLet me know if you need anything else.",
        "Based on image [1]: {answer}",
        "Sure!\n```\n{answer}\n```\nDone.",
    ],
)
def test_block_run_when_llm_answer_is_not_clean_json(template: str) -> None:
    # given
    answer = json.dumps({"plate": "KA01", "tags": ["a", "b"], "box": {"x": 1}})
    raw_json = template.replace("{answer}", answer)

    # when
    result = JSONParserBlockV2().run(
        raw_json=raw_json, expected_fields=["plate", "tags", "box"]
    )

    # then
    assert result == {
        "error_status": False,
        "plate": "KA01",
        "tags": ["a", "b"],
        "box": {"x": 1},
    }


@pytest.mark.parametrize(
    "raw_json",
    [
        '[{"a": "1"}]',
        'Result: [{"a": "1"}]',
        '```\n[{"a": "1"}]\n```',
        'Result: {"a": "1"}, {"a": "2"}',
        '{"a": "1"}\n{"a": "2',
        '```json\n{"a": "1", "b": {"c": 2}, "d": "cut o',
        "```json\nno answer\n```",
        "no answer",
        "",
        '{"a": ' * 100_000,
    ],
)
def test_block_run_when_llm_answer_has_no_single_complete_object(raw_json: str) -> None:
    # when
    result = JSONParserBlockV2().run(raw_json=raw_json, expected_fields=["a"])

    # then
    assert result == {"error_status": True, "a": None}
