from typing import List, Union

from roboflow_workflows.errors import ReferenceTypeError
from roboflow_workflows.execution_engine.entities.types import (
    DICTIONARY_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    WILDCARD_KIND,
    Kind,
)


def validate_reference_kinds(
    expected: List[Union[Kind, str]],
    actual: List[Union[Kind, str]],
    error_message: str,
) -> None:
    expected_kind_names = set(_get_kind_name(kind=e) for e in expected)
    actual_kind_names = set(_get_kind_name(kind=a) for a in actual)
    if "*" in expected_kind_names or "*" in actual_kind_names:
        return None
    if len(expected_kind_names.intersection(actual_kind_names)) == 0:
        raise ReferenceTypeError(
            public_message=error_message,
            context="workflow_compilation | execution_graph_construction",
        )


def requires_native_obb_input_check(
    expected: List[Kind], actual: List[Union[Kind, str]]
) -> bool:
    """Mark references that can compile with a kind other than the actual value.

    A mixed-kind output can satisfy an ordinary detection input on paper even
    when the value at runtime is native OBB.

    Args:
        expected: The kinds the receiving input supports.
        actual: The kinds the producing reference can emit.

    Returns:
        Whether to reject native detections at the receiving step's runtime boundary.
    """
    expected_names = {_get_kind_name(kind) for kind in expected}
    actual_names = {_get_kind_name(kind) for kind in actual}
    native_or_wildcard = {
        ORIENTED_OBJECT_DETECTION_PREDICTION_KIND.name,
        WILDCARD_KIND.name,
    }
    # A dictionary input can consume the serialized response as data.
    if expected_names == {DICTIONARY_KIND.name}:
        return False

    return bool(actual_names & native_or_wildcard) and not (
        expected_names & native_or_wildcard
    )


def _get_kind_name(kind: Union[Kind, str]) -> str:
    if isinstance(kind, Kind):
        return kind.name
    return kind
