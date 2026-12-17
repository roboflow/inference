"""Canonical registry ids of models requested through legacy routes.

Kept free of configuration imports so ``legacy_env`` may use it before any
configuration module is read.
"""

from inference_sdk.http.utils.aliases import resolve_roboflow_model_alias

_REGISTRY_ID_ALIASES = {"perception_encoder": "perception-encoder"}
# Valid only while the platform serves both ids with the same weights and access.
_SHARED_MODEL_IDS = {"sam3/sam3_interactive": "sam3/sam3_final"}


def registry_id_for(model_id: str) -> str:
    resolved = resolve_roboflow_model_alias(model_id)
    resolved = _SHARED_MODEL_IDS.get(resolved, resolved)
    dataset, separator, version = resolved.partition("/")
    alias = _REGISTRY_ID_ALIASES.get(dataset)
    if alias is None:
        return resolved
    return f"{alias}{separator}{version}"
