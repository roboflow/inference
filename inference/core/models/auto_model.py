from typing import Any, Dict, List, Optional, Union

from inference.core.env import MODELS_AUTO_NEGOTIATION_OVERRIDES
from inference.core.exceptions import InvalidEnvironmentVariableError
from inference.models.aliases import resolve_roboflow_model_alias
from inference_models import AutoModel as InferenceModelsAutoModel


def _by_meaning(parameters: Dict[str, Any]) -> Dict[str, List[Any]]:
    # one value and one-element list mean the same, order of a list does not matter
    return {
        name: sorted(value) if isinstance(value, list) else [value]
        for name, value in parameters.items()
    }


def _resolve_aliases_in_overrides(
    overrides: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    # Keys are stored as resolved model IDs. Most adapters hand over the model ID as requested
    # (alias included), hence `AutoModel.from_pretrained(...)` resolves the alias for the lookup.
    result = {}
    for model_id, parameters in overrides.items():
        resolved_model_id = resolve_roboflow_model_alias(model_id=model_id)
        declared = result.setdefault(resolved_model_id, parameters)
        if _by_meaning(declared) != _by_meaning(parameters):
            raise InvalidEnvironmentVariableError(
                f"`MODELS_AUTO_NEGOTIATION_OVERRIDES` holds different parameters for `{model_id}` "
                f"and another key which names the same model (`{resolved_model_id}`)."
            )
    return result


_OVERRIDES_BY_RESOLVED_MODEL_ID = _resolve_aliases_in_overrides(
    overrides=MODELS_AUTO_NEGOTIATION_OVERRIDES
)


class AutoModel(InferenceModelsAutoModel):
    """`inference-models` auto-loader which applies `MODELS_AUTO_NEGOTIATION_OVERRIDES`.

    Server code must load models through this class, not `inference_models.AutoModel`,
    otherwise the operator's per-model overrides are ignored.
    """

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str,
        backend: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ) -> Any:
        """Loads the model, layering auto-negotiation parameters - later layer wins:

        1. `backend` - server-wide default: adapters pass here the backends which are
            left after `DISABLED_INFERENCE_MODELS_BACKENDS` is applied.
        2. `MODELS_AUTO_NEGOTIATION_OVERRIDES` entry for the model.
        3. `kwargs` - explicit asks of whoever requested the model load.
        """
        # alias is resolved for the lookup only - the model ID is forwarded as given
        overrides = _OVERRIDES_BY_RESOLVED_MODEL_ID.get(
            resolve_roboflow_model_alias(model_id=model_id_or_path), {}
        )
        return super().from_pretrained(
            model_id_or_path=model_id_or_path,
            **{"backend": backend, **overrides, **kwargs},
        )
