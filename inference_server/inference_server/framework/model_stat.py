from __future__ import annotations

import asyncio
import math
import time
from collections import OrderedDict
from typing import Any, NamedTuple, Optional

from inference_model_manager.pipelines import (
    InvalidPipelineIdError,
    PipelineRequest,
    is_pipeline_model_id,
    resolve_pipeline_request,
)
from inference_models.configuration import ROBOFLOW_API_HOST
from inference_models.errors import (
    ModelNotFoundError,
    ModelRetrievalError,
    RetryError,
    UnauthorizedModelAccessError,
)
from inference_models.weights_providers.roboflow import (
    LOCAL_API_KEY,
    get_one_page_of_model_metadata,
    handle_response_errors,
    roboflow_secure_gateway_proxy_url_builder,
)
from inference_server import configuration, platform_http
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.fanout import gather_bounded
from inference_server.hosted.assume_identity import (
    ENFORCE_CREDITS_VERIFICATION_HEADER,
    add_assume_identity_headers,
    enforce_credits_verification,
)

_CACHE_MAXSIZE = configuration.MODEL_STAT_CACHE_SIZE
_CACHE_TTL_S = configuration.MODEL_STAT_CACHE_TTL_S


class ModelStat(NamedTuple):
    """What the registry reports about a model before it is loaded.

    Attributes:
        task_type: Registry task type, such as ``object-detection``.
        default_action: Action run when a request names none.
        model_architecture: Registry ``modelArchitecture``; None when unknown.
        model_variant: Registry ``modelVariant``; None when unknown.
        model_latency_ms: Registry ``modelLatencyMs`` when finite and positive;
            None otherwise.
    """

    task_type: str
    default_action: str
    model_architecture: Optional[str] = None
    model_variant: Optional[str] = None
    model_latency_ms: Optional[float] = None


class _TtlLruCache:
    def __init__(self, maxsize: int, ttl_s: float):
        self._maxsize = maxsize
        self._ttl = ttl_s
        self._data: "OrderedDict[tuple, tuple[float, ModelStat]]" = OrderedDict()

    def get(self, key: tuple) -> Optional[ModelStat]:
        entry = self._data.get(key)
        if entry is None:
            return None
        ts, value = entry
        if time.monotonic() - ts > self._ttl:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: tuple, value: ModelStat) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (time.monotonic(), value)
        while len(self._data) > self._maxsize:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()


_DEFAULT_ACTION_BY_TASK_TYPE: dict[str, str] = {
    "vlm": "prompt",
    "embedding": "embed_images",
    "interactive-instance-segmentation": "embed",
}


_cache: _TtlLruCache = _TtlLruCache(_CACHE_MAXSIZE, _CACHE_TTL_S)
_inflight: dict[tuple, asyncio.Task] = {}


async def stat_model_while_checking_auth(
    common_params: CommonRequestParams,
) -> tuple[str, str]:
    stat = await stat_model_details_while_checking_auth(common_params)

    return (stat.task_type, stat.default_action)


async def stat_model_details_while_checking_auth(
    common_params: CommonRequestParams,
    *,
    allow_passthrough_ids: bool = True,
    via_stat_route: bool = False,
) -> ModelStat:
    """Describe a model through the registry while checking the caller's access.

    Args:
        common_params: Model id and API key of the request.
        allow_passthrough_ids: If False, ``passthrough`` and ``passthrough/<v>``
            are looked up in the registry like any project instead of being
            reported as the built-in passthrough model.
        via_stat_route: If True, ask the registry's access-check route
            (``/models/v1/external/stat``) instead of its weights route.

    Returns:
        Task type, default action and, when the registry reports them, the
        model architecture and variant.

    Raises:
        PermissionError: When the key may not access the model.
        LookupError: When the model is unknown.
        RuntimeError: When the registry cannot be reached or answers nothing.
    """
    if allow_passthrough_ids and (
        common_params.model_id == "passthrough"
        or common_params.model_id.startswith("passthrough/")
    ):
        return ModelStat("passthrough", "infer")

    extra_headers = _platform_stat_headers()
    key = (
        common_params.model_id,
        common_params.api_key,
        tuple(sorted(extra_headers.items())),
        via_stat_route,
    )

    cached = _cache.get(key)
    if cached is not None:
        return cached

    task = _inflight.get(key)
    if task is None:
        task = asyncio.create_task(
            _fetch_cache_and_map(common_params, key, extra_headers, via_stat_route)
        )
        _inflight[key] = task
        task.add_done_callback(lambda _t: _inflight.pop(key, None))

    return await task


async def _fetch_cache_and_map(
    common_params: CommonRequestParams,
    key: tuple[str, str, tuple[tuple[str, str], ...], bool],
    extra_headers: dict[str, str],
    via_stat_route: bool,
) -> ModelStat:
    result = await _fetch_and_map(common_params, extra_headers, via_stat_route)
    if not is_pipeline_model_id(common_params.model_id):
        _cache.set(key, result)
    return result


def _pipeline_request(model_id: str) -> Optional[PipelineRequest]:
    try:
        return resolve_pipeline_request(model_id)
    except InvalidPipelineIdError as exc:
        raise LookupError(str(exc)) from exc


async def _authorize_pipeline_stages(
    request: PipelineRequest, api_key: str, via_stat_route: bool
) -> None:
    await gather_bounded(
        *(
            stat_model_details_while_checking_auth(
                CommonRequestParams(model_id=stage_model_id, api_key=api_key),
                via_stat_route=via_stat_route,
            )
            for stage_model_id in request.stage_model_ids
            if stage_model_id is not None
        )
    )


def _platform_stat_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    if (
        configuration.ENFORCE_CREDITS_VERIFICATION
        and enforce_credits_verification.get()
    ):
        headers[ENFORCE_CREDITS_VERIFICATION_HEADER] = "true"
    add_assume_identity_headers(headers)
    return headers


class _RegistryStat(NamedTuple):
    task_type: Any
    model_architecture: Any
    model_variant: Any
    model_latency_ms: Any


def _get_model_stat(
    model_id: str,
    api_key: Optional[str] = None,
    extra_headers: Optional[dict[str, str]] = None,
    proxy_url_builder: Any = None,
) -> _RegistryStat:
    headers = dict(extra_headers or {})
    if api_key and api_key != LOCAL_API_KEY:
        headers["Authorization"] = f"Bearer {api_key}"
    url = proxy_url_builder(
        f"{ROBOFLOW_API_HOST}/models/v1/external/stat", {"modelId": model_id}
    )
    try:
        response = platform_http.retry_transient_platform_failures(
            lambda: platform_http.get_keeping_secrets_on_origin(
                url, headers=headers, timeout=platform_http.API_REQUEST_TIMEOUT_S
            )
        )
    except OSError as error:
        raise RetryError(
            message="Connectivity error",
            help_url="https://inference-models.roboflow.com/errors/file-download/#retryerror",
        ) from error
    handle_response_errors(response=response, operation_name="get model metadata")
    try:
        model_metadata = response.json()["modelMetadata"]
        registry_stat = _RegistryStat(
            task_type=model_metadata["taskType"],
            model_architecture=model_metadata["modelArchitecture"],
            model_variant=model_metadata.get("modelVariant"),
            model_latency_ms=model_metadata.get("modelLatencyMs"),
        )
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ModelRetrievalError(
            message=f"Could not decode Roboflow API response when trying to "
            f"retrieve model {model_id}.",
            help_url="https://inference-models.roboflow.com/errors/model-retrieval/#modelretrievalerror",
        ) from error

    return registry_stat


def _reported_label(meta: object, name: str) -> Optional[str]:
    label = getattr(meta, name, None)
    if not isinstance(label, str) or not label:
        return None

    return label


def _reported_latency_ms(meta: object) -> Optional[float]:
    latency = getattr(meta, "model_latency_ms", None)
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        return None
    if not math.isfinite(latency) or latency <= 0:
        return None

    return float(latency)


async def _fetch_and_map(
    common_params: CommonRequestParams,
    extra_headers: dict[str, str],
    via_stat_route: bool,
) -> ModelStat:
    pipeline_request = _pipeline_request(common_params.model_id)
    if pipeline_request is not None:
        await _authorize_pipeline_stages(
            pipeline_request, common_params.api_key, via_stat_route
        )
        family, _, stages = common_params.model_id.partition("/")
        return ModelStat(
            pipeline_request.family.task_type,
            pipeline_request.family.default_action,
            model_architecture=family,
            model_variant=stages or None,
        )

    fetch_kwargs: dict = {
        "model_id": common_params.model_id,
        "api_key": common_params.api_key or None,
        "proxy_url_builder": roboflow_secure_gateway_proxy_url_builder,
        "extra_headers": platform_http.build_platform_service_headers(
            explicit_headers=extra_headers
        ),
    }
    fetch = _get_model_stat if via_stat_route else get_one_page_of_model_metadata
    try:
        meta = await asyncio.to_thread(fetch, **fetch_kwargs)
    except UnauthorizedModelAccessError as exc:
        raise PermissionError(str(exc)) from exc
    except ModelNotFoundError as exc:
        raise LookupError(str(exc)) from exc
    except (RetryError, ModelRetrievalError, OSError) as exc:
        raise RuntimeError(str(exc) or "Roboflow registry unreachable") from exc

    task_type = (meta.task_type or "").strip()
    if not task_type:
        raise RuntimeError(
            f"Roboflow registry returned empty taskType for model_id={common_params.model_id!r}"
        )

    default_action = _DEFAULT_ACTION_BY_TASK_TYPE.get(task_type, "infer")
    return ModelStat(
        task_type,
        default_action,
        model_architecture=_reported_label(meta, "model_architecture"),
        model_variant=_reported_label(meta, "model_variant"),
        model_latency_ms=_reported_latency_ms(meta),
    )


def _reset_cache_for_tests() -> None:
    _cache.clear()
    _inflight.clear()
