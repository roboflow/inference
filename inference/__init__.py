import os

# prometheus_client picks file-backed (multiprocess) metric values when the
# PROMETHEUS_MULTIPROC_DIR key exists, even when it is empty, and then fails to
# create metrics. An empty value means "multiprocess mode off", so remove the
# key before prometheus_client is imported.
for _multiprocess_dir_env in ("PROMETHEUS_MULTIPROC_DIR", "prometheus_multiproc_dir"):
    if os.environ.get(_multiprocess_dir_env) == "":
        os.environ.pop(_multiprocess_dir_env)
del _multiprocess_dir_env

# OFFLINE_MODE and the dependency environment (Hugging Face, Ultralytics
# offline switches and cache locations) are established process-wide by
# inference_models at import time - the single owner of that decision.
# Import it before anything else so the latch exists no matter which
# package the user touches first. `inference` depends on `inference_models`
# unconditionally, so this import cannot fail on a supported install.
import inference_models  # noqa: F401  isort: skip

from typing import TYPE_CHECKING, Any, Callable, Dict

if TYPE_CHECKING:
    from inference.core.interfaces.stream.inference_pipeline import InferencePipeline
    from inference.core.interfaces.stream.stream import Stream
    from inference.core.models.base import Model
    from inference.models.utils import get_model, get_roboflow_model

_LAZY_ATTRIBUTES: Dict[str, Callable[[], Any]] = {
    "Model": lambda: _import_from("inference.core.models.base", "Model"),
    "Stream": lambda: _import_from("inference.core.interfaces.stream.stream", "Stream"),
    "InferencePipeline": lambda: _import_from(
        "inference.core.interfaces.stream.inference_pipeline", "InferencePipeline"
    ),
    "get_model": lambda: _import_from("inference.models.utils", "get_model"),
    "get_roboflow_model": lambda: _import_from(
        "inference.models.utils", "get_roboflow_model"
    ),
}


def _import_from(module_path: str, attribute_name: str) -> Any:
    """Import and return an attribute from the specified module."""
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, attribute_name)


def __getattr__(name: str) -> Any:
    """Implement lazy loading for module attributes."""
    if name in _LAZY_ATTRIBUTES:
        return _LAZY_ATTRIBUTES[name]()
    raise AttributeError(f"module 'inference' has no attribute '{name}'")


__all__ = [
    "InferencePipeline",
    "Stream",
    "get_model",
    "get_roboflow_model",
    "Model",
]
