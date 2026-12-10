import json
import os
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar, Union

from inference.core.exceptions import InvalidEnvironmentVariableError

T = TypeVar("T")


def safe_env_to_type(
    variable_name: str,
    default_value: Optional[T] = None,
    type_constructor: Optional[Union[Type[T], Callable[[str], T]]] = None,
) -> Optional[T]:
    """
    Converts env variable to specified type, but only if variable is set - otherwise default is returned.
    If `type_constructor` is not given - value of type str will be returned.
    """
    if variable_name not in os.environ:
        return default_value
    variable_value = os.environ[variable_name]
    if type_constructor is None:
        return variable_value
    return type_constructor(variable_value)


def str2bool(value: Any) -> bool:
    """
    Converts an environment variable to a boolean value.

    Args:
        value (str or bool): The environment variable value to be converted.

    Returns:
        bool: The converted boolean value.

    Raises:
        InvalidEnvironmentVariableError: If the value is not 'true', 'false', or a boolean.
    """
    if isinstance(value, bool):
        return value
    if not issubclass(type(value), str):
        raise InvalidEnvironmentVariableError(
            f"Expected a boolean environment variable (true or false) but got '{value}'"
        )
    if value.lower() == "true":
        return True
    elif value.lower() == "false":
        return False
    else:
        raise InvalidEnvironmentVariableError(
            f"Expected a boolean environment variable (true or false) but got '{value}'"
        )


def safe_split_value(
    value: Optional[str],
    delimiter: str = ",",
    strip: bool = False,
) -> Optional[List[str]]:
    """
    Splits a separated environment variable into a list.

    Args:
        value (str): The environment variable value to be split.
        delimiter(str): Delimiter to be used
        strip (bool): Strip leading and trailing whitespace

    Returns:
        list or None: The split values as a list, or None if the input is None.
    """
    if value is None:
        return None
    else:
        result = value.split(delimiter)
        if strip:
            result = [element.strip() for element in result if len(element.strip())]
        return result


SUPPORTED_MODELS_AUTO_NEGOTIATION_OVERRIDES = {
    "backend",
    "quantization",
    "model_package_id",
}


def parse_models_auto_negotiation_overrides(
    value: Optional[str],
) -> Dict[str, Dict[str, Any]]:
    """
    Parses `MODELS_AUTO_NEGOTIATION_OVERRIDES` - JSON object mapping model ID (or alias) into
    parameters of `inference-models` auto-negotiation that are to be enforced for that model, for example:
    `{"yolov8n-640": {"backend": ["onnx"], "quantization": "fp16"}, "my-project/3": {"model_package_id": "abc"}}`.

    Values are handed to `AutoModel.from_pretrained(...)` unchanged, hence only the structure and parameters
    names are verified here. To support new parameter - extend `SUPPORTED_MODELS_AUTO_NEGOTIATION_OVERRIDES`.

    Raises:
        InvalidEnvironmentVariableError: If the value is not JSON object of the shape described above.
    """
    if not value:
        return {}
    try:
        overrides = json.loads(value)
    except ValueError as error:
        raise InvalidEnvironmentVariableError(
            f"`MODELS_AUTO_NEGOTIATION_OVERRIDES` must be valid JSON: {error}"
        ) from error
    if not isinstance(overrides, dict) or not all(
        isinstance(parameters, dict) for parameters in overrides.values()
    ):
        raise InvalidEnvironmentVariableError(
            "`MODELS_AUTO_NEGOTIATION_OVERRIDES` must be JSON object mapping model ID into "
            "JSON object with auto-negotiation parameters."
        )
    for model_id, parameters in overrides.items():
        unsupported = set(parameters) - SUPPORTED_MODELS_AUTO_NEGOTIATION_OVERRIDES
        if unsupported:
            raise InvalidEnvironmentVariableError(
                f"`MODELS_AUTO_NEGOTIATION_OVERRIDES` for model `{model_id}` holds unsupported parameters: "
                f"{sorted(unsupported)}. Supported: {sorted(SUPPORTED_MODELS_AUTO_NEGOTIATION_OVERRIDES)}."
            )
    return overrides
