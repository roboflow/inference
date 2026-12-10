from typing import Any, Dict, List, Optional, Union

from inference.core.env import MODELS_AUTO_NEGOTIATION_OVERRIDES
from inference.models.aliases import resolve_roboflow_model_alias
from inference_models import AutoModel as InferenceModelsAutoModel


def _resolve_aliases_in_overrides(
    overrides: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    # Adapters hand over model IDs with aliases already resolved, so the mapping is keyed the same way.
    return {
        resolve_roboflow_model_alias(model_id=model_id): parameters
        for model_id, parameters in overrides.items()
    }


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
        overrides = _OVERRIDES_BY_RESOLVED_MODEL_ID.get(model_id_or_path, {})
        return super().from_pretrained(
            model_id_or_path=model_id_or_path,
            **{"backend": backend, **overrides, **kwargs},
        )
