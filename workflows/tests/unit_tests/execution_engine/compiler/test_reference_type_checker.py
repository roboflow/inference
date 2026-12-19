from typing import List

import pytest
from roboflow_workflows.errors import ReferenceTypeError
from roboflow_workflows.execution_engine.entities.types import (
    DICTIONARY_KIND,
    INTEGER_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    STRING_KIND,
    WILDCARD_KIND,
    Kind,
)
from roboflow_workflows.execution_engine.v1.compiler.reference_type_checker import (
    requires_native_obb_input_check,
    validate_reference_kinds,
)


def test_validate_reference_types_when_there_is_strict_kinds_match() -> None:
    # when
    validate_reference_kinds(
        expected=[STRING_KIND],
        actual=[STRING_KIND],
        error_message="some error",
    )

    # then - no error


@pytest.mark.parametrize(
    "expected, actual",
    [
        ([STRING_KIND, INTEGER_KIND], [INTEGER_KIND]),
        ([INTEGER_KIND], [STRING_KIND, INTEGER_KIND]),
    ],
)
def test_validate_reference_types_when_kinds_matches_by_union(
    expected: List[Kind],
    actual: List[Kind],
) -> None:
    # when
    validate_reference_kinds(
        expected=expected,
        actual=actual,
        error_message="some error",
    )

    # then - no error


@pytest.mark.parametrize(
    "expected, actual",
    [
        ([STRING_KIND, INTEGER_KIND], [WILDCARD_KIND]),
        ([WILDCARD_KIND], [STRING_KIND, INTEGER_KIND]),
        ([WILDCARD_KIND], [WILDCARD_KIND]),
    ],
)
def test_validate_reference_types_when_kinds_matches_by_wild_card(
    expected: List[Kind],
    actual: List[Kind],
) -> None:
    # when
    validate_reference_kinds(
        expected=expected,
        actual=actual,
        error_message="some error",
    )

    # then - no error


def test_validate_reference_kinds_when_there_is_no_match_in_kinds() -> None:
    # when
    with pytest.raises(ReferenceTypeError):
        validate_reference_kinds(
            expected=[STRING_KIND],
            actual=[INTEGER_KIND],
            error_message="some error",
        )


def test_only_ambiguous_references_to_non_oriented_inputs_need_a_runtime_check():
    ordinary = OBJECT_DETECTION_PREDICTION_KIND
    oriented = ORIENTED_OBJECT_DETECTION_PREDICTION_KIND
    assert requires_native_obb_input_check([ordinary], [WILDCARD_KIND])
    assert requires_native_obb_input_check([ordinary], [ordinary, oriented])
    assert not requires_native_obb_input_check([oriented], [oriented])
    assert not requires_native_obb_input_check([ordinary], [ordinary])
    assert not requires_native_obb_input_check([DICTIONARY_KIND], [WILDCARD_KIND])
