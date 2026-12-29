from typing import Any, List

from roboflow_workflows.core_steps.common.deserializers import (
    deserialize_action_recognition_prediction_kind,
    deserialize_action_recognition_result_kind,
)
from roboflow_workflows.core_steps.common.query_language.entities.enums import (
    ActionRecognitionPredictionProperty,
    ActionRecognitionProperty,
)
from roboflow_workflows.core_steps.common.query_language.errors import (
    InvalidInputTypeError,
)
from roboflow_workflows.core_steps.common.serializers import (
    serialize_action_recognition_prediction_kind,
)
from roboflow_workflows.errors import RuntimeInputError
from roboflow_workflows.execution_engine.entities.base import (
    ActionRecognitionPrediction,
)


def extract_action_recognition_property(
    value: Any,
    *,
    property_name: ActionRecognitionProperty,
    execution_context: str,
    **kwargs,
) -> Any:
    """Read a public field from the model's per-frame result.

    Args:
        value: Model result or its serialized workflow parameter.
        property_name: Result field to return.
        execution_context: Operation location used for error reporting.
        **kwargs: Execution parameters supplied by the query language engine.

    Returns:
        The selected field, including a null bound during warm-up.

    Raises:
        InvalidInputTypeError: If the value is not a valid action recognition result.
    """
    try:
        result = deserialize_action_recognition_result_kind(
            parameter=execution_context, value=value
        )
    except RuntimeInputError as error:
        raise InvalidInputTypeError(
            public_message="Expected a valid action recognition result.",
            context=f"step_execution | roboflow_query_language_evaluation | {execution_context}",
            inner_error=error,
        ) from error

    result_field = getattr(result, property_name.value)
    return result_field


def extract_action_recognition_predictions_property(
    value: Any,
    *,
    property_name: ActionRecognitionPredictionProperty,
    execution_context: str,
    **kwargs,
) -> List[Any]:
    """Read one field from each action range of a list.

    Args:
        value: List of action ranges, as entities or their serialized dicts.
        property_name: Range field to return.
        execution_context: Operation location used for error reporting.
        **kwargs: Execution parameters supplied by the query language engine.

    Returns:
        One value per range, in list order.

    Raises:
        InvalidInputTypeError: If the value is not a list of action ranges.
    """
    predictions = _action_ranges(value, execution_context=execution_context)
    values = [getattr(entry, property_name.value) for entry in predictions]

    return values


def action_recognition_predictions_to_dictionaries(
    value: Any, *, execution_context: str, **kwargs
) -> List[dict]:
    """Convert each action range to its workflow JSON representation.

    Args:
        value: List of action ranges, as entities or their serialized dicts.
        execution_context: Operation location used for error reporting.
        **kwargs: Execution parameters supplied by the query language engine.

    Returns:
        One dictionary per range in input order.

    Raises:
        InvalidInputTypeError: If the value is not a list of action ranges.
    """
    predictions = _action_ranges(value, execution_context=execution_context)
    dictionaries = serialize_action_recognition_prediction_kind(value=predictions)

    return dictionaries


def _action_ranges(
    value: Any, *, execution_context: str
) -> List[ActionRecognitionPrediction]:
    if isinstance(value, list) and all(
        isinstance(entry, ActionRecognitionPrediction) for entry in value
    ):
        return value

    try:
        predictions = deserialize_action_recognition_prediction_kind(
            parameter=execution_context, value=value
        )
    except RuntimeInputError as error:
        raise InvalidInputTypeError(
            public_message="Expected a list of action recognition ranges.",
            context=f"step_execution | roboflow_query_language_evaluation | {execution_context}",
            inner_error=error,
        ) from error

    return predictions
