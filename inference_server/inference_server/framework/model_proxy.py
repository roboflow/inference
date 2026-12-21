from typing import Any, Callable, Optional

from inference_server.framework.entities import CommonRequestParams


class ModelProxy:
    """Stands in for the model in the typed serializers.

    Args:
        class_names: Class names the serializers name class ids with.
    """

    __slots__ = ("class_names",)

    def __init__(self, class_names: Optional[list] = None):
        self.class_names = class_names


NO_CLASS_NAMES = ModelProxy()

_CLASS_NAMES_SERIALIZERS: set = set()


def uses_loaded_class_names(serializer: Callable[..., Any]) -> Callable[..., Any]:
    """Mark an output serializer that names classes from ``loaded_model_proxy``.

    Args:
        serializer: Output serializer of a handler description.

    Returns:
        The serializer, unchanged.
    """
    _CLASS_NAMES_SERIALIZERS.add(serializer)

    return serializer


def needs_loaded_class_names(serializer: Callable[..., Any]) -> bool:
    """Tell whether an output serializer reads the loaded model's class names.

    Args:
        serializer: Output serializer of a handler description.

    Returns:
        True when the serializer was marked with ``uses_loaded_class_names``.
    """
    needed = serializer in _CLASS_NAMES_SERIALIZERS

    return needed


def loaded_model_proxy(common: CommonRequestParams) -> ModelProxy:
    """Proxy of the model a request ran on, with the class names of that load.

    Args:
        common: Request whose ``loaded_class_names`` the dispatch resolved.

    Returns:
        The proxy; its class names are None when the dispatch resolved none.
    """
    proxy = ModelProxy(class_names=common.loaded_class_names)

    return proxy
