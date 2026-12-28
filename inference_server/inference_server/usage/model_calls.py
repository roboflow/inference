"""``model`` usage rows of model calls, labelled as the legacy server labels them.

A model is described by any object with the label attributes of a legacy
route (``task_type``, ``model_class_name``, ``model_mro_names``,
``model_architecture``, ``model_variant``, ``model_latency_ms``,
``input_height``, ``input_width``), such as ``ModelLabels``.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

from inference_model_manager.backends.decode import header_pixels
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

_HEADER_BYTES = 4096
_JPEG_HEADER_STEPS = 256
_JPEG_SIGNATURE = b"\xff\xd8\xff"
_NPY_SIGNATURE = b"\x93NUMPY"
_NPY_HEADER_BYTES = 256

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
    "class_names",
    "input_height",
    "input_width",
    "model_class_name",
    "model_mro_names",
)
METADATA_WAIT_S = 0.25
METADATA_RETRY_S = 5.0

_loaded_models: "dict[str, dict]" = {}
_loaded_generations: "dict[str, Any]" = {}
_asked_generations: "dict[str, Any]" = {}
_expires_at = 0.0
_retry_at = 0.0
_refresh_task: "Optional[asyncio.Task]" = None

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


def model_labels(stat: ModelStat, metadata: Optional[dict]) -> ModelLabels:
    """Label a model from the registry's description and its loaded metadata.

    Args:
        stat: Registry description of the model.
        metadata: ``loaded_model_metadata`` of the model; None when unknown.

    Returns:
        Labels of the model.
    """
    metadata = metadata or {}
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


async def loaded_model_metadata(gateway: Any, model_id: str) -> Optional[dict]:
    """Usage labels of a loaded model, cached like legacy routes.

    One ``stats()`` call, shared by every request, fills the labels of all
    loaded models for ``LEGACY_ROUTE_METADATA_TTL_S``. Labels already cached,
    however old, are returned at once while the call renews them. A model
    without cached labels waits for the call at most ``METADATA_WAIT_S``. A
    new call starts only when none is running and either ``METADATA_RETRY_S``
    has passed since the last one ended or no call was started yet for the
    model's current ``load_generation``. A model whose cached class names are
    not known to belong to that generation also waits for the call at most
    ``METADATA_WAIT_S``, and is still answered with its cached labels.

    Args:
        gateway: Gateway the model is loaded on.
        model_id: Model id the gateway reports the model under.

    Returns:
        The model's ``LOADED_MODEL_FIELDS`` known when the wait ends, None
        when its labels are unknown.
    """
    global _refresh_task
    now = _clock()
    generation = load_generation(gateway, model_id)
    metadata = _loaded_models.get(model_id)
    names_current = (
        generation is None or _loaded_generations.get(model_id) == generation
    )
    if metadata is not None and names_current and now < _expires_at:
        return metadata

    unasked = generation is not None and _asked_generations.get(model_id) != generation
    if _refresh_task is None and (now >= _retry_at or unasked):
        for watched in {*_loaded_models, model_id}:
            _asked_generations[watched] = load_generation(gateway, watched)
        _refresh_task = asyncio.ensure_future(_refresh(gateway))
    if (metadata is None or not names_current) and _refresh_task is not None:
        await asyncio.wait([_refresh_task], timeout=METADATA_WAIT_S)

    metadata = _loaded_models.get(model_id)

    return metadata


def cached_model_metadata(model_id: str) -> Optional[dict]:
    """Usage labels of a loaded model as cached, however old.

    Args:
        model_id: Model id the gateway reports the model under.

    Returns:
        The cached ``LOADED_MODEL_FIELDS``, None when none are cached.
    """
    metadata = _loaded_models.get(model_id)

    return metadata


def cached_class_names(model_id: str, generation: Any) -> Optional[list]:
    """Class names cached for one load generation of a model.

    Names are served for as long as they were read from that generation.

    Args:
        model_id: Model id the gateway reports the model under.
        generation: ``load_generation`` the names must belong to.

    Returns:
        The cached class names, None when none are cached for that
        generation or the gateway reports no generation.
    """
    metadata = _loaded_models.get(model_id)
    if (
        metadata is None
        or generation is None
        or _loaded_generations.get(model_id) != generation
    ):
        return None

    class_names = metadata.get("class_names")

    return class_names


def load_generation(gateway: Any, model_id: str) -> Any:
    """Load generation of a model as the gateway reports it.

    Args:
        gateway: Gateway the model is loaded on.
        model_id: Model id the gateway reports the model under.

    Returns:
        The gateway's ``load_generation`` of the model, None when the gateway
        reports none.
    """
    gateway_load_generation = getattr(gateway, "load_generation", None)
    if gateway_load_generation is None:
        return None

    generation = gateway_load_generation(model_id)

    return generation


async def _refresh(gateway: Any) -> None:
    global _loaded_models, _loaded_generations, _expires_at, _retry_at, _refresh_task
    try:
        stats = await gateway.stats()
        entries = loaded_model_entries(stats.get("models") or {})
        loaded_models = {}
        loaded_generations = {}
        for model_id, entry in entries.items():
            if is_loading_model_entry(entry):
                continue
            loaded_models[model_id] = {
                name: entry[name] for name in LOADED_MODEL_FIELDS if name in entry
            }
            generation = load_generation(gateway, model_id)
            if model_id in _asked_generations:
                if _asked_generations[model_id] == generation:
                    loaded_generations[model_id] = generation
        _loaded_models = loaded_models
        _loaded_generations = loaded_generations
        _expires_at = _clock() + configuration.LEGACY_ROUTE_METADATA_TTL_S
    except Exception as error:
        logger.debug("Model labels were not refreshed: %s", type(error).__name__)
    finally:
        _retry_at = _clock() + METADATA_RETRY_S
        _refresh_task = None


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
    response_error: Optional[BaseException] = None,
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
        response_error: What building the response raised after the call
            succeeded. It marks the row failed; the row keeps the model-side
            duration, because the model itself ran.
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
        error=error if error is not None else response_error,
    )


def record_encoded_images_call(
    labels: ModelLabels,
    model_id: str,
    *,
    api_key: Optional[str],
    images: Sequence[bytes],
    labels_known: bool,
    duration: float,
    error: Optional[BaseException],
) -> None:
    """Record the ``model`` row of a call on encoded images; never raises.

    Args:
        labels: Labels of the model.
        model_id: Model id as requested.
        api_key: Key the model is called with.
        images: Encoded images of the call; their pixel counts are read only
            when the model has no fixed input size, from the header and in
            work that does not grow with the image. An image whose pixel
            count is not found that way lands in the ``unknown`` bucket.
        labels_known: Whether the loaded model's labels are known; when they
            are not, every image lands in the ``unknown`` bucket.
        duration: Round trip of the call in seconds.
        error: What the call raised, if it failed.
    """
    try:
        read_sizes = labels_known and (
            megapixel_bucket(labels.input_height, labels.input_width)
            == MEGAPIXEL_BUCKET_UNKNOWN
        )
        record_model_call(
            labels,
            model_id,
            api_key=api_key,
            image_sizes=[
                _encoded_image_size(data) if read_sizes else (None, None)
                for data in images
            ],
            duration=duration,
            model_durations=None,
            error=error,
        )
    except Exception as failure:
        logger.debug("Model call was not recorded: %s", type(failure).__name__)


def _encoded_image_size(data: bytes) -> Tuple[Optional[int], Optional[int]]:
    try:
        if data[:3] == _JPEG_SIGNATURE:
            pixels = _jpeg_frame_pixels(data)
        elif data[:6] == _NPY_SIGNATURE:
            width, height = image_dims(data[:_NPY_HEADER_BYTES])
            pixels = width * height
        else:
            pixels = header_pixels(data[:_HEADER_BYTES])
    except Exception:
        return None, None

    if not pixels:
        return None, None

    # Only the pixel count is read; the bucket depends on nothing else.
    return pixels, 1


def _jpeg_frame_pixels(data: bytes) -> int:
    """Pixel count from a JPEG frame header found within the step limit, else 0."""
    size = len(data)
    offset = 2
    for _ in range(_JPEG_HEADER_STEPS):
        if offset + 4 > size:
            break

        marker = data[offset + 1]
        if data[offset] != 0xFF or marker == 0xFF:
            offset += 1
        elif marker in (0x01, 0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            offset += 2
        elif 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if offset + 9 > size:
                break

            height = int.from_bytes(data[offset + 5 : offset + 7], "big")
            width = int.from_bytes(data[offset + 7 : offset + 9], "big")
            return width * height
        else:
            length = int.from_bytes(data[offset + 2 : offset + 4], "big")
            if length < 2:
                break

            offset += 2 + length

    return 0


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
