"""Legacy environment compatibility for the inference server.

Maps the environment variable names and defaults of the legacy inference
server onto the names the new packages read. Every entry is justified in
``inference_server/docs/legacy_env.md``.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

LEGACY_ENV_ALIASES = {
    "MAX_ACTIVE_MODELS": "INFERENCE_MAX_ACTIVE_MODELS",
    "PRELOAD_MODELS": "INFERENCE_PRELOAD_MODELS",
    "MEMORY_FREE_THRESHOLD": "INFERENCE_MEMORY_FREE_THRESHOLD",
    "API_KEY": "ROBOFLOW_API_KEY",
    "LEGACY_MMP_LOAD_WAIT_S": "INFERENCE_LEGACY_LOAD_TIMEOUT_S",
    "LEGACY_MMP_INFER_TIMEOUT_S": "INFERENCE_INFER_TIMEOUT_S",
}

LEGACY_FLAG_ALIASES = {
    "RUNS_ON_JETSON": "RUNNING_ON_JETSON",
}

LEGACY_DEFAULTS = {
    "ALLOW_URL_TO_NON_GLOBAL_ADDRESSES": "True",
    "MAX_IMAGE_URL_REDIRECTS": "30",
    "ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM": "True",
}

ROBOFLOW_SERVICE_URLS = {
    ("us", "prod"): {
        "api": "https://api.roboflow.com",
        "app": "https://app.roboflow.com",
    },
    ("us", "staging"): {
        "api": "https://api.roboflow.one",
        "app": "https://app.roboflow.one",
    },
    ("eu", "prod"): {
        "api": "https://api.roboflow.eu",
        "app": "https://app.roboflow.eu",
    },
    ("eu", "staging"): {
        "api": "https://api.roboflow-eu.one",
        "app": "https://app.roboflow-eu.one",
    },
}

DERIVED_URL_DEFAULTS = {
    "API_BASE_URL": "api",
    "BUILDER_ORIGIN": "app",
}

_LEGACY_PREFERRED_NEW_NAMES = frozenset({"ROBOFLOW_API_KEY"})
_DEFAULT_REGION = "us"
_US_PROD_PROJECT_NAME = "roboflow-platform"
_TRUE_FLAG_VALUES = frozenset({"true", "1", "yes", "y", "t"})
_VLLM_PROXY_TRUE_VALUES = frozenset({"true", "1", "yes", "y", "on"})


_AUTO_NEGOTIATION_OVERRIDES_ENV = "MODELS_AUTO_NEGOTIATION_OVERRIDES"


def _resolve_region() -> str:
    region = os.environ.get("ROBOFLOW_REGION", _DEFAULT_REGION).strip().lower()
    if region not in {known_region for known_region, _ in ROBOFLOW_SERVICE_URLS}:
        return _DEFAULT_REGION

    return region


def _resolve_environment() -> str:
    environment = os.environ.get("ROBOFLOW_ENVIRONMENT")
    if environment is not None:
        return "prod" if environment.strip().lower() == "prod" else "staging"

    project = os.environ.get("PROJECT", _US_PROD_PROJECT_NAME)
    if project != _US_PROD_PROJECT_NAME:
        return "staging"

    return "prod"


def _apply_derived_defaults() -> None:
    environment = _resolve_environment()
    if "ROBOFLOW_ENVIRONMENT" not in os.environ and "PROJECT" in os.environ:
        os.environ["ROBOFLOW_ENVIRONMENT"] = environment

    service_urls = ROBOFLOW_SERVICE_URLS[(_resolve_region(), environment)]
    for name, service in DERIVED_URL_DEFAULTS.items():
        os.environ.setdefault(name, service_urls[service])

    os.environ.setdefault("ROBOFLOW_API_HOST", os.environ["API_BASE_URL"])


def _apply_aliases(*, skipped_new_names: frozenset = frozenset()) -> None:
    for legacy_name, new_name in LEGACY_ENV_ALIASES.items():
        if new_name in skipped_new_names:
            continue
        if legacy_name in os.environ and new_name not in os.environ:
            os.environ[new_name] = os.environ[legacy_name]
            logger.warning("Legacy env %s mapped to %s", legacy_name, new_name)


def _apply_flag_aliases() -> None:
    for legacy_name, new_name in LEGACY_FLAG_ALIASES.items():
        if legacy_name not in os.environ or new_name in os.environ:
            continue

        if os.environ[legacy_name].strip().lower() in _TRUE_FLAG_VALUES:
            os.environ[new_name] = "True"
            logger.warning("Legacy env %s mapped to %s", legacy_name, new_name)


def _normalize_vllm_proxy_flag() -> None:
    if "VLLM_PROXY_ENABLED" in os.environ:
        enabled = os.environ["VLLM_PROXY_ENABLED"].strip().lower()
        os.environ["VLLM_PROXY_ENABLED"] = str(enabled in _VLLM_PROXY_TRUE_VALUES)


def _by_meaning(parameters: Any) -> Any:
    """Return override parameters in a form equal for entries that mean the same.

    Matches what the legacy server compares after validation: an unset (null)
    parameter is dropped, one value equals a one-element list, and the order of
    a list does not matter. A value that is not yet validated and has another
    shape is returned as written.
    """
    if not isinstance(parameters, dict):
        return parameters
    try:
        return {
            name: sorted(value) if isinstance(value, list) else [value]
            for name, value in parameters.items()
            if value is not None
        }
    except TypeError:
        return parameters


def _add_registry_ids_to_auto_negotiation_overrides() -> None:
    """Make ``MODELS_AUTO_NEGOTIATION_OVERRIDES`` keys match legacy routes.

    The model manager matches keys exactly, and legacy routes hand it the
    registry id of the requested model (``yolov8n-640`` arrives as ``coco/3``).
    Each entry is therefore repeated under its registry id; the key as written
    stays for ``/v2`` routes, which hand over the id as requested. A value
    that is not a JSON object is left for the model manager to reject.

    Raises:
        ValueError: Two keys name the same model with parameters of different
            meaning.
    """
    raw = os.environ.get(_AUTO_NEGOTIATION_OVERRIDES_ENV)
    if not raw:
        return
    try:
        overrides = json.loads(raw)
    except ValueError:
        return
    if not isinstance(overrides, dict):
        return
    # Imported here, not at module level: it pulls in inference_sdk, whose
    # configuration reads the environment at import, so it must not load
    # before apply_legacy_env has written the legacy aliases and defaults.
    from inference_server.registry_ids import registry_id_for

    completed = dict(overrides)
    for model_id, parameters in overrides.items():
        registry_id = registry_id_for(model_id)
        declared = completed.setdefault(registry_id, parameters)
        if _by_meaning(declared) != _by_meaning(parameters):
            raise ValueError(
                f"`{_AUTO_NEGOTIATION_OVERRIDES_ENV}` holds different parameters "
                f"for `{model_id}` and `{registry_id}`, which name the same model."
            )
    os.environ[_AUTO_NEGOTIATION_OVERRIDES_ENV] = json.dumps(completed)


def apply_legacy_env() -> None:
    """Write legacy environment aliases and defaults into ``os.environ``.

    First the aliases below are applied to the process environment, then the
    ``.env`` file of the working directory is loaded like on the legacy server,
    without replacing variables that are already set, so a value from the
    process environment under either name beats one from ``.env``, which beats
    every default below. ``API_KEY`` is copied only after the load, because
    ``ROBOFLOW_API_KEY`` wins over it from either source like on the legacy
    server. Then the region-dependent legacy defaults
    are derived: ``API_BASE_URL``
    and ``BUILDER_ORIGIN`` from ``ROBOFLOW_REGION`` and ``PROJECT`` /
    ``ROBOFLOW_ENVIRONMENT`` when unset, ``ROBOFLOW_ENVIRONMENT`` from
    ``PROJECT`` when only the latter is set, and ``ROBOFLOW_API_HOST`` from
    the resulting ``API_BASE_URL`` when unset. Then every legacy name that is
    set while its new name is unset is copied to the new name with a warning;
    a flag alias propagates only a value that parses as true. A set
    ``VLLM_PROXY_ENABLED`` is rewritten to ``True`` or ``False`` with the
    legacy spellings. Then every
    legacy default is applied to a new name that is still unset. Finally each
    ``MODELS_AUTO_NEGOTIATION_OVERRIDES`` entry is repeated under the registry
    id of its model. Explicit
    values always win. Runs before any configuration module is imported and
    is safe to call more than once.
    """
    _apply_aliases(skipped_new_names=_LEGACY_PREFERRED_NEW_NAMES)
    _apply_flag_aliases()
    load_dotenv(Path.cwd() / ".env")
    _apply_derived_defaults()
    _apply_aliases()
    _apply_flag_aliases()
    _normalize_vllm_proxy_flag()

    for name, value in LEGACY_DEFAULTS.items():
        os.environ.setdefault(name, value)
    # last: it imports inference_sdk, which reads the environment at import
    _add_registry_ids_to_auto_negotiation_overrides()
