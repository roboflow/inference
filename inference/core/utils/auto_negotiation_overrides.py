from typing import Annotated, Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from inference.core.exceptions import InvalidEnvironmentVariableError
from inference_models.models.auto_loaders.entities import BackendType
from inference_models.weights_providers.entities import Quantization


class ModelAutoNegotiationOverrides(BaseModel):
    """Parameters of `inference-models` auto-negotiation that operator may set for a single model.

    Field names are names of `AutoModel.from_pretrained(...)` parameters. To support new parameter - add a field.
    """

    model_config = ConfigDict(extra="forbid")

    backend: Optional[
        Union[BackendType, Annotated[List[BackendType], Field(min_length=1)]]
    ] = None
    quantization: Optional[
        Union[Quantization, Annotated[List[Quantization], Field(min_length=1)]]
    ] = None
    model_package_id: Optional[Annotated[str, Field(min_length=1)]] = None


_OVERRIDES_ADAPTER = TypeAdapter(
    Dict[Annotated[str, Field(min_length=1)], ModelAutoNegotiationOverrides]
)


def parse_models_auto_negotiation_overrides(value: str) -> Dict[str, Dict[str, Any]]:
    """
    Parses `MODELS_AUTO_NEGOTIATION_OVERRIDES` - JSON object mapping model ID (or alias) into
    `ModelAutoNegotiationOverrides`, for example:
    `{"yolov8n-640": {"backend": ["onnx"], "quantization": "fp16"}, "my-project/3": {"model_package_id": "abc"}}`.

    Returns:
        Mapping from model ID into keyword arguments for `AutoModel.from_pretrained(...)`.

    Raises:
        InvalidEnvironmentVariableError: If the value is not valid JSON, holds unknown parameter
            or a value which is not accepted for the parameter.
    """
    try:
        overrides = _OVERRIDES_ADAPTER.validate_json(value)
    except ValidationError as error:
        raise InvalidEnvironmentVariableError(
            f"Invalid value of `MODELS_AUTO_NEGOTIATION_OVERRIDES` variable: {error}"
        ) from error
    return {
        model_id: parameters.model_dump(mode="json", exclude_none=True)
        for model_id, parameters in overrides.items()
    }
