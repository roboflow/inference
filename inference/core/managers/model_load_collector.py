import contextvars
import fnmatch
import json
import string
import threading
from typing import Optional, Tuple


class ModelLoadCollector:
    """Thread-safe collector for model cold start events during a request.

    A single instance is shared across all threads handling a single request.
    Each entry stores a model_id alongside the load time.

    Mirrors the design of RemoteProcessingTimeCollector from inference_sdk.
    """

    def __init__(self):
        self._entries: list = []  # list of (model_id, load_time) tuples
        self._lock = threading.Lock()

    def record(self, model_id: str, load_time: float) -> None:
        with self._lock:
            self._entries.append((model_id, load_time))

    def has_data(self) -> bool:
        with self._lock:
            return len(self._entries) > 0

    def snapshot_entries(self) -> list:
        with self._lock:
            return list(self._entries)

    def summarize(self, max_detail_bytes: int = 4096) -> Tuple[float, Optional[str]]:
        """Return (total_load_time, entries_json_or_none).

        Returns the total model load time and a JSON string of individual
        entries.  If the JSON exceeds *max_detail_bytes*, the detail string
        is omitted (None).
        """
        entries = self.snapshot_entries()
        total = sum(t for _, t in entries)
        detail = json.dumps([{"m": m, "t": t} for m, t in entries])
        if len(detail) > max_detail_bytes:
            detail = None
        return total, detail


model_load_info: contextvars.ContextVar[Optional[ModelLoadCollector]] = (
    contextvars.ContextVar("model_load_info", default=None)
)


class RequestModelIds:
    """Thread-safe set of model IDs used during a request."""

    def __init__(self):
        self._ids: set = set()
        self._lock = threading.Lock()

    def add(self, model_id: str) -> None:
        with self._lock:
            self._ids.add(model_id)

    def get_ids(self) -> set:
        with self._lock:
            return set(self._ids)


request_model_ids: contextvars.ContextVar[Optional[RequestModelIds]] = (
    contextvars.ContextVar("request_model_ids", default=None)
)

request_workflow_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "request_workflow_id", default=None
)

# Set by HTTP middleware; read by ModelManager.add_model to track which
# request paths trigger model loads.  Defaults to None so non-HTTP usage
# (SDK, tests, scripts) silently skips path tracking.
current_request_path: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "current_request_path", default=None
)

_BODY_ROUTED_MODEL_ID_MAX_LENGTH = 200
_BODY_ROUTED_MODEL_ID_MAX_SEGMENTS = 4
_BODY_ROUTED_MODEL_ID_CHARACTERS = frozenset(
    string.ascii_letters + string.digits + "._-"
)
# Queue names that async-serverless's producer leaves on the endpoint's queue
# (body_model_routing.excluded_queue_patterns: the wildcard patterns of the GPU
# consumer pools' exclude_path_patterns). "*" matches any run of characters,
# "/" included. Keep in sync with the producer's configuration.
_BODY_ROUTED_EXCLUDED_PATH_PATTERNS = ("*/workflows/*",)


def body_routed_request_path(endpoint: str, model_id: str) -> Optional[str]:
    """Build the request path recorded for an endpoint that takes its model ID
    from the JSON body: ``<endpoint>/<model_id>``, with the model ID exactly as
    the client sent it.

    It names the queue async-serverless's producer puts the request on, so the
    consumer finds the instances that already have the model loaded.

    Args:
        endpoint: Route the request arrived on, e.g. ``/infer/embeddings``.
        model_id: Model ID from the request body.

    Returns:
        The path, or ``None`` when the model ID is not one to four segments of
        letters, digits, ``.``, ``_`` and ``-``, or when the path matches a
        pattern the producer leaves on the endpoint's queue, such as
        ``*/workflows/*``. The caller then keeps the path of the endpoint.
    """
    if len(model_id) > _BODY_ROUTED_MODEL_ID_MAX_LENGTH:
        return None

    segments = model_id.split("/")
    if len(segments) > _BODY_ROUTED_MODEL_ID_MAX_SEGMENTS:
        return None

    for segment in segments:
        if segment in {"", ".", ".."}:
            return None

        if not _BODY_ROUTED_MODEL_ID_CHARACTERS.issuperset(segment):
            return None

    request_path = f"{endpoint}/{model_id}"
    for pattern in _BODY_ROUTED_EXCLUDED_PATH_PATTERNS:
        if fnmatch.fnmatchcase(request_path, pattern):
            return None

    return request_path
