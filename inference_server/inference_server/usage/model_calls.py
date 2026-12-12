"""``model`` usage rows of model calls, labelled as the legacy server labels them.

A model is described by any object with the label attributes of a legacy
route (``task_type``, ``model_class_name``, ``model_mro_names``,
``model_architecture``, ``model_variant``, ``model_latency_ms``,
``input_height``, ``input_width``), such as ``ModelLabels``.
"""

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

from inference_sdk.http.utils.aliases import resolve_roboflow_model_alias
from inference_server import configuration
from inference_server.framework.model_stat import ModelStat
from inference_server.gateway import is_loading_model_entry, loaded_model_entries
from inference_server.legacy.common import image_dims
from inference_server.usage.rows import (
    MEGAPIXEL_BUCKET_UNKNOWN,
    USAGE_SCOPE,
    add_megapixel_bucket,
    execution_duration,
    megapixel_bucket,
    record_model_usage,
)

logger = logging.getLogger(__name__)

_LEGACY_CORE_MODEL_DESCRIPTORS: dict[str, tuple[str, str]] = {
    "clip": ("clip", "embedding"),
    "depth-anything-v2": ("depth-anything-v2", "depth-estimation"),
    "depth-anything-v3": ("depth-anything-v3", "depth-estimation"),
    "doctr": ("doctr", "ocr"),
    "easy_ocr": ("easy_ocr", "ocr"),
    "grounding_dino": ("grounding-dino", "object-detection"),
    "moondream2": ("moondream2", "llm"),
    "owlv2": ("owlv2", "object-detection"),
    "perception_encoder": ("perception_encoder", "embedding"),
    "pp_ocr": ("pp_ocr", "ocr"),
    "qwen3_5-0.8b": ("qwen3_5-0.8b", "lmm"),
    "qwen3_5-2b": ("qwen3_5-2b", "lmm"),
    "qwen3_5-4b": ("qwen3_5-4b", "lmm"),
    "qwen3_8-27b": ("qwen3_8-27b", "lmm"),
    "sam": ("sam", "unsupervised-segmentation"),
    "sam2": ("sam2", "unsupervised-segmentation"),
    "sam3": ("sam3", "unsupervised-segmentation"),
    "smolvlm2": ("smolvlm-2.2b-instruct", "lmm"),
    "trocr": ("trocr", "ocr"),
    "yolo_world": ("yolo-world", "object-detection"),
}

_LEGACY_USAGE_TASK_TYPES = {
    "multi-label-classification": "classification",
    "open-vocabulary-object-detection": "object-detection",
    "interactive-instance-segmentation": "unsupervised-segmentation",
    "structured-ocr": "ocr",
    "text-only-ocr": "ocr",
    "vlm": "lmm",
}

_LEGACY_TASK_TYPE_BY_MODEL_CLASS = {
    "MoonDream2HF": "llm",
    "SAMTorch": "unsupervised-segmentation",
    "SAM2Torch": "unsupervised-segmentation",
    "SAM3Torch": "unsupervised-segmentation",
    "RFDetrForOrientedObjectDetectionONNX": "oriented-object-detection",
    "RFDetrForOrientedObjectDetectionTRT": "oriented-object-detection",
}

REGISTRY_TASK_TYPE_ALIASES = {"obb-detection": "oriented-object-detection"}

LOADED_MODEL_FIELDS = (
    "input_height",
    "input_width",
    "model_class_name",
    "model_mro_names",
)
MAX_LOADED_MODELS = 256
METADATA_WAIT_S = 0.25
METADATA_RETRY_COOLDOWN_S = 5.0
METADATA_REFRESH_TIMEOUT_S = 5.0
METADATA_TIMEOUT_COOLDOWN_S = 30.0

_loaded_models: "OrderedDict[str, Tuple[float, dict, bool]]" = OrderedDict()
_refreshes: "dict[str, asyncio.Task]" = {}

ImageSize = Optional[Tuple[Any, Any]]


@dataclass
class ModelLabels:
    """Labels of a model called without a legacy route.

    Attributes:
        task_type: Task type, with the registry's aliases resolved.
        model_class_name: Class of the loaded model, when known.
        model_mro_names: Class hierarchy of the loaded model, when known.
        model_architecture: Registry ``modelArchitecture``, when known.
        model_variant: Registry ``modelVariant``, when known.
        model_latency_ms: Registry ``modelLatencyMs``, when known.
        input_height: Fixed input height of the model, when known.
        input_width: Fixed input width of the model, when known.
    """

    task_type: str
    model_class_name: Optional[str] = None
    model_mro_names: list[str] = field(default_factory=list)
    model_architecture: Optional[str] = None
    model_variant: Optional[str] = None
    model_latency_ms: Optional[float] = None
    input_height: Optional[int] = None
    input_width: Optional[int] = None


def model_labels(stat: ModelStat, metadata: dict) -> ModelLabels:
    """Label a model from the registry's description and its loaded metadata.

    Args:
        stat: Registry description of the model.
        metadata: ``loaded_model_metadata`` of the model; empty when unknown.

    Returns:
        Labels of the model.
    """
    labels = ModelLabels(
        task_type=REGISTRY_TASK_TYPE_ALIASES.get(stat.task_type, stat.task_type),
        model_class_name=metadata.get("model_class_name"),
        model_mro_names=list(metadata.get("model_mro_names") or []),
        model_architecture=stat.model_architecture,
        model_variant=stat.model_variant,
        model_latency_ms=stat.model_latency_ms,
        input_height=metadata.get("input_height"),
        input_width=metadata.get("input_width"),
    )

    return labels


async def loaded_model_metadata(gateway: Any, model_id: str) -> dict:
    """Usage labels of a loaded model, cached per model like legacy routes.

    An entry younger than ``LEGACY_ROUTE_METADATA_TTL_S`` is served from the
    cache. Otherwise one refresh per model asks the gateway's ``stats()``,
    shared by every request that misses meanwhile and never cancelled with
    them. A request with labels already cached, however old, gets them at
    once; one without waits for the refresh at most ``METADATA_WAIT_S``. A
    model that is missing or still loading, or a ``stats()`` that fails, keeps
    its earlier labels and is not asked again for
    ``METADATA_RETRY_COOLDOWN_S``; a ``stats()`` that does not answer within
    ``METADATA_REFRESH_TIMEOUT_S`` is not asked again for
    ``METADATA_TIMEOUT_COOLDOWN_S``. At most ``MAX_LOADED_MODELS`` models are
    cached or refreshed.

    Args:
        gateway: Gateway the model is loaded on.
        model_id: Model id the gateway reports the model under.

    Returns:
        The model's ``LOADED_MODEL_FIELDS`` known when the wait ends, empty
        when none are known.
    """
    cached = _loaded_models.get(model_id)
    if cached is not None and _clock() < cached[0]:
        _loaded_models.move_to_end(model_id)
        return cached[1]

    refresh = _refreshes.get(model_id)
    if refresh is None and len(_refreshes) < MAX_LOADED_MODELS:
        refresh = asyncio.ensure_future(_refresh(gateway, model_id))
        _refreshes[model_id] = refresh
    if refresh is not None and (cached is None or not cached[2]):
        try:
            await asyncio.wait_for(asyncio.shield(refresh), METADATA_WAIT_S)
        except asyncio.TimeoutError:
            pass

    metadata = cached_model_metadata(model_id)

    return metadata


def cached_model_metadata(model_id: str) -> dict:
    """Usage labels of a loaded model as cached, however old.

    Args:
        model_id: Model id the gateway reports the model under.

    Returns:
        The cached ``LOADED_MODEL_FIELDS``, empty when none are cached.
    """
    cached = _loaded_models.get(model_id)
    if cached is None:
        return {}

    return cached[1]


async def _refresh(gateway: Any, model_id: str) -> None:
    try:
        try:
            stats = await asyncio.wait_for(gateway.stats(), METADATA_REFRESH_TIMEOUT_S)
            entry = loaded_model_entries(stats.get("models") or {}).get(model_id)
        except asyncio.TimeoutError:
            _keep_earlier(model_id, METADATA_TIMEOUT_COOLDOWN_S)
            return
        except Exception:
            entry = None
        if entry is None or is_loading_model_entry(entry):
            _keep_earlier(model_id, METADATA_RETRY_COOLDOWN_S)
            return

        metadata = {name: entry[name] for name in LOADED_MODEL_FIELDS if name in entry}
        _store(model_id, metadata, configuration.LEGACY_ROUTE_METADATA_TTL_S, True)
    finally:
        _refreshes.pop(model_id, None)


def _keep_earlier(model_id: str, cooldown_s: float) -> None:
    cached = _loaded_models.get(model_id)
    if cached is None:
        _store(model_id, {}, cooldown_s, False)
        return

    _store(model_id, cached[1], cooldown_s, cached[2])


def _store(model_id: str, metadata: dict, ttl_s: float, known: bool) -> None:
    _loaded_models[model_id] = (_clock() + ttl_s, metadata, known)
    _loaded_models.move_to_end(model_id)
    while len(_loaded_models) > MAX_LOADED_MODELS:
        _loaded_models.popitem(last=False)


def _clock() -> float:
    return time.monotonic()


def legacy_task_type(route: Any, model_id: str) -> str:
    """Name the task type as the legacy server reports it.

    Args:
        route: Route of the loaded model.
        model_id: Model id as requested.

    Returns:
        Legacy task type name.
    """
    family = resolve_roboflow_model_alias(model_id).partition("/")[0]
    core = _LEGACY_CORE_MODEL_DESCRIPTORS.get(family)
    if core is not None:
        return core[1]
    for class_name in [route.model_class_name, *route.model_mro_names]:
        by_class = _LEGACY_TASK_TYPE_BY_MODEL_CLASS.get(class_name)
        if by_class is not None:
            return by_class
    return _LEGACY_USAGE_TASK_TYPES.get(route.task_type, route.task_type)


def model_usage_details(route: Any, model_id: str) -> dict[str, Any]:
    """Labels of a ``model`` row as the legacy server reports them.

    Args:
        route: Route or labels of the model.
        model_id: Model id as requested, aliases resolved.

    Returns:
        Architecture, latency, variant, task type and fixed input size, when
        known.
    """
    architecture = route.model_architecture
    variant = route.model_variant
    task_type = legacy_task_type(route, model_id)
    family, _, suffix = model_id.partition("/")
    core = _LEGACY_CORE_MODEL_DESCRIPTORS.get(family)
    if core is not None:
        architecture = core[0]
        variant = suffix or None

    details: dict[str, Any] = {}
    if architecture:
        details["model_architecture"] = architecture
    if route.model_latency_ms is not None:
        details["model_latency_ms"] = float(route.model_latency_ms)
    if variant:
        details["model_variant"] = variant
    details["task_type"] = task_type
    if route.input_height is not None and route.input_width is not None:
        details["model_input_height"] = route.input_height
        details["model_input_width"] = route.input_width

    return details


def record_model_call(
    route: Any,
    model_id: str,
    *,
    api_key: Optional[str],
    image_sizes: Sequence[ImageSize],
    duration: float,
    model_durations: Optional[list[Optional[float]]],
    error: Optional[BaseException],
) -> None:
    """Record the ``model`` row of one model call on the request's scope.

    Args:
        route: Route or labels of the model.
        model_id: Model id as requested.
        api_key: Key the model is called with.
        image_sizes: ``(height, width)`` of every input of the call, None for
            a text input; one frame per image, at least one per call.
        duration: Round trip of the call in seconds.
        model_durations: Model-side seconds per input, when all are known.
        error: What the call raised, if it failed.
    """
    scope = USAGE_SCOPE.get()
    if scope is None:
        return

    present = [size for size in image_sizes if size is not None]
    frames = max(1, len(present))
    model_duration = execution_duration(
        _model_duration(duration, model_durations, error)
    )
    record_model_usage(
        scope,
        model_id=model_id,
        api_key=api_key,
        frames=frames,
        duration=model_duration,
        details=model_usage_details(route, resolve_roboflow_model_alias(model_id)),
        megapixel_buckets=_megapixel_buckets(
            route, image_sizes, frames, model_duration, model_durations
        ),
        error=error,
    )


def record_encoded_images_call(
    labels: ModelLabels,
    model_id: str,
    *,
    api_key: Optional[str],
    images: Sequence[bytes],
    duration: float,
    error: Optional[BaseException],
) -> None:
    """Record the ``model`` row of a call on encoded images; never raises.

    Args:
        labels: Labels of the model.
        model_id: Model id as requested.
        api_key: Key the model is called with.
        images: Encoded images of the call; an image whose size cannot be
            read lands in the ``unknown`` bucket.
        duration: Round trip of the call in seconds.
        error: What the call raised, if it failed.
    """
    try:
        record_model_call(
            labels,
            model_id,
            api_key=api_key,
            image_sizes=[_encoded_image_size(data) for data in images],
            duration=duration,
            model_durations=None,
            error=error,
        )
    except Exception as failure:
        logger.debug("Model call was not recorded: %s", type(failure).__name__)


def _encoded_image_size(data: bytes) -> Tuple[Optional[int], Optional[int]]:
    try:
        width, height = image_dims(data)
    except Exception:
        return None, None

    return height, width


def _model_duration(
    round_trip: float,
    model_durations: Optional[list[Optional[float]]],
    error: Optional[BaseException],
) -> float:
    if error is not None:
        return round_trip
    if not model_durations or any(value is None for value in model_durations):
        return round_trip

    total = float(sum(model_durations))

    return total


def _megapixel_buckets(
    route: Any,
    image_sizes: Sequence[ImageSize],
    frames: int,
    duration: float,
    model_durations: Optional[list[Optional[float]]],
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    present = [index for index, size in enumerate(image_sizes) if size is not None]
    if not present:
        add_megapixel_bucket(
            buckets, MEGAPIXEL_BUCKET_UNKNOWN, frames=frames, duration=duration
        )
        return buckets
    fixed = megapixel_bucket(route.input_height, route.input_width)
    if fixed != MEGAPIXEL_BUCKET_UNKNOWN:
        add_megapixel_bucket(buckets, fixed, frames=frames, duration=duration)
        return buckets

    weights = _duration_weights(present, model_durations)
    for index, weight in zip(present, weights):
        height, width = image_sizes[index]
        add_megapixel_bucket(
            buckets,
            megapixel_bucket(height, width),
            frames=1,
            duration=duration * weight,
        )

    return buckets


def _duration_weights(
    present: list[int], model_durations: Optional[list[Optional[float]]]
) -> list[float]:
    even = [1.0 / len(present)] * len(present)
    if not model_durations or len(model_durations) < len(present):
        return even
    measured = [model_durations[index] for index in present]
    if any(value is None for value in measured):
        return even
    total = float(sum(measured))
    if total <= 0:
        return even

    weights = [value / total for value in measured]

    return weights
