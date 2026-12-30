from __future__ import annotations

import asyncio
import contextvars
import functools
import math
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Generic, NamedTuple, Optional, TypeVar

import requests

from inference_model_manager.dispatch import discover_actions_by_mro
from inference_model_manager.pipelines import (
    InvalidPipelineIdError,
    PipelineRequest,
    is_pipeline_model_id,
    resolve_pipeline_request,
)
from inference_models.configuration import ROBOFLOW_API_HOST
from inference_models.errors import (
    ForbiddenModelAccessError,
    ModelNotFoundError,
    ModelRetrievalError,
    PaymentRequiredModelAccessError,
    RetryError,
    UnauthorizedModelAccessError,
    UsagePausedModelAccessError,
)
from inference_models.models.auto_loaders.models_registry import (
    REGISTERED_MODELS,
    RegistryEntry,
)
from inference_models.weights_providers.roboflow import (
    LOCAL_API_KEY,
    get_one_page_of_model_metadata,
    handle_response_errors,
    roboflow_secure_gateway_proxy_url_builder,
)
from inference_server import configuration, platform_http
from inference_server.auth import _key_hash
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.fanout import gather_bounded
from inference_server.framework.registry import DYNAMIC_MODELS_HANDLERS
from inference_server.hosted.assume_identity import (
    ENFORCE_CREDITS_VERIFICATION_HEADER,
    add_assume_identity_headers,
    enforce_credits_verification,
)
from inference_server.workflow_credentials import (
    is_workflow_grant,
    workflow_service_headers,
)

_CACHE_MAXSIZE = configuration.MODEL_STAT_CACHE_SIZE
_CACHE_TTL_S = configuration.MODEL_STAT_CACHE_TTL_S
_NEGATIVE_CACHE_TTL_S = 10.0
_LOOKUP_DEADLINE_S = platform_http.API_REQUEST_TIMEOUT_S
_LOOKUP_THREADS = 32
_ACCESS_REFUSALS = (
    PaymentRequiredModelAccessError,
    ForbiddenModelAccessError,
    UsagePausedModelAccessError,
)


class ModelStat(NamedTuple):
    """What the registry reports about a model before it is loaded.

    Attributes:
        task_type: Registry task type, such as ``object-detection``.
        default_action: The task type's default action.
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


class _Refusal(NamedTuple):
    error_type: type[ModelRetrievalError]
    message: str
    help_url: Optional[str]


_V = TypeVar("_V")


class _TtlLruCache(Generic[_V]):
    def __init__(self, maxsize: int, ttl_s: float):
        self._maxsize = maxsize
        self._ttl = ttl_s
        self._data: "OrderedDict[tuple, tuple[float, _V]]" = OrderedDict()

    def get(self, key: tuple) -> Optional[_V]:
        entry = self._data.get(key)
        if entry is None:
            return None
        ts, value = entry
        if time.monotonic() - ts > self._ttl:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: tuple, value: _V) -> None:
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


def _declared_actions(registered: Any) -> Optional[tuple[str, ...]]:
    lazy_class = (
        registered.model_class if isinstance(registered, RegistryEntry) else registered
    )
    # Only the class's own config is read: walking its MRO would import the model.
    declared = discover_actions_by_mro([lazy_class._class_name])
    defaults = [name for name, spec in declared.items() if spec["default"]]
    if len(defaults) != 1:
        return None

    actions = (defaults[0], *(name for name in declared if name != defaults[0]))

    return actions


def _model_families() -> dict[tuple[str, str], Optional[tuple[str, ...]]]:
    families: dict[tuple[str, str], Optional[tuple[str, ...]]] = {}
    for (architecture, task_type, _backend), registered in REGISTERED_MODELS.items():
        key = (architecture, task_type)
        actions = _declared_actions(registered)
        if key in families and families[key] != actions:
            actions = None
        families[key] = actions

    return families


_MODEL_FAMILIES = _model_families()


def model_family_actions(
    task_type: str, model_architecture: Optional[str]
) -> Optional[tuple[str, ...]]:
    """Actions a model family declares, before any model of it is loaded.

    Args:
        task_type: Registry task type, such as ``vlm``.
        model_architecture: Registry ``modelArchitecture``, such as ``florence-2``.

    Returns:
        The family's actions with its default action first, or None when they
        cannot be known without loading the model.
    """
    actions = _MODEL_FAMILIES.get((model_architecture, task_type))

    return actions


def model_default_action(stat: ModelStat) -> str:
    """The action a v2 request that names none runs on the model.

    Args:
        stat: The model as the registry describes it.

    Returns:
        The model family's default action when v2 dispatch serves it, else
        the task type's default action.
    """
    family = model_family_actions(stat.task_type, stat.model_architecture)
    if family is not None and (stat.task_type, family[0]) in DYNAMIC_MODELS_HANDLERS:
        return family[0]

    return stat.default_action


_cache: _TtlLruCache[ModelStat] = _TtlLruCache(_CACHE_MAXSIZE, _CACHE_TTL_S)
_negative_cache: _TtlLruCache[_Refusal] = _TtlLruCache(
    _CACHE_MAXSIZE, _NEGATIVE_CACHE_TTL_S
)
_inflight: dict[tuple, asyncio.Task] = {}
_lookup_executor = ThreadPoolExecutor(
    max_workers=_LOOKUP_THREADS, thread_name_prefix="registry-lookup"
)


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
        RuntimeError: When the registry cannot be reached, answers nothing or
            refuses the key (see ``registry_refusal_status``).
    """
    if allow_passthrough_ids and (
        common_params.model_id == "passthrough"
        or common_params.model_id.startswith("passthrough/")
    ):
        return ModelStat("passthrough", "infer")

    extra_headers = _platform_stat_headers()
    key = _lookup_key(
        common_params.model_id,
        common_params.api_key,
        extra_headers=extra_headers,
        via_stat_route=via_stat_route,
    )

    if is_workflow_grant(common_params.api_key):
        # Every access needs its own decision, including concurrent dispatches.
        return await _fetch_cache_and_map(
            common_params, key, extra_headers, via_stat_route=True
        )
    cached = _cache.get(key)
    if cached is not None:
        return cached

    refusal = _negative_cache.get(key)
    if refusal is not None:
        registry_error = refusal.error_type(refusal.message, refusal.help_url)
        raise _server_error(registry_error) from registry_error

    task = _inflight.get(key)
    if task is None:
        task = asyncio.create_task(
            _fetch_cache_and_map(common_params, key, extra_headers, via_stat_route)
        )
        _inflight[key] = task
        task.add_done_callback(functools.partial(_forget_inflight, key))

    stat = await asyncio.shield(task)

    return stat


def _lookup_key(
    model_id: str,
    api_key: Optional[str],
    *,
    extra_headers: dict[str, str],
    via_stat_route: bool,
) -> tuple[str, str, str, bool]:
    headers_hash = _key_hash(repr(sorted(extra_headers.items())))
    key = (model_id, _key_hash(api_key or ""), headers_hash, via_stat_route)

    return key


def _forget_inflight(key: tuple, task: asyncio.Task) -> None:
    if _inflight.get(key) is task:
        del _inflight[key]
    if not task.cancelled():
        task.exception()


async def _fetch_cache_and_map(
    common_params: CommonRequestParams,
    key: tuple[str, str, str, bool],
    extra_headers: dict[str, str],
    via_stat_route: bool,
) -> ModelStat:
    cacheable = not is_workflow_grant(
        common_params.api_key
    ) and not is_pipeline_model_id(common_params.model_id)
    deadline = time.monotonic() + _LOOKUP_DEADLINE_S
    try:
        result = await asyncio.wait_for(
            _fetch_and_map(common_params, extra_headers, via_stat_route, deadline),
            timeout=_LOOKUP_DEADLINE_S,
        )
    except asyncio.TimeoutError:
        raise RuntimeError(
            "Roboflow registry lookup timed out"
        ) from requests.exceptions.Timeout()
    except (LookupError, RuntimeError) as error:
        cause = error.__cause__
        if cacheable and isinstance(cause, (ModelNotFoundError, *_ACCESS_REFUSALS)):
            _negative_cache.set(
                key, _Refusal(type(cause), str(cause.args[0]), cause.help_url)
            )
        raise

    if cacheable:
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
    *,
    deadline: float,
) -> _RegistryStat:
    headers = dict(extra_headers or {})
    if api_key and api_key != LOCAL_API_KEY:
        headers["Authorization"] = f"Bearer {api_key}"
    url = proxy_url_builder(
        f"{ROBOFLOW_API_HOST.rstrip('/')}/models/v1/external/stat",
        {"modelId": model_id},
    )

    grant = is_workflow_grant(api_key)
    if grant:
        proof = workflow_service_headers(
            grant=api_key,
            secret=platform_http.sendable_internal_service_secret(),
            method="GET",
            api_base_url=configuration.API_BASE_URL,
            url=url,
            wrapped_url=platform_http.wrap_url(url),
            verify_ssl=configuration.ROBOFLOW_API_VERIFY_SSL,
        )
        if not proof:
            raise RuntimeError("Delegated model authorization unavailable")
        headers.update(proof)

    def send() -> requests.Response:
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            raise requests.exceptions.Timeout("Roboflow registry lookup deadline")

        timeout = min(platform_http.API_REQUEST_TIMEOUT_S, remaining_s)
        if grant:
            response = requests.get(
                url, headers=headers, timeout=timeout, allow_redirects=False
            )
            if 300 <= response.status_code < 400:
                raise RuntimeError("Delegated model authorization redirected")
        else:
            response = platform_http.get_keeping_secrets_on_origin(
                url, headers=headers, timeout=timeout
            )

        return response

    try:
        response = platform_http.retry_transient_platform_failures(send)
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
    deadline: float,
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
    fetch = get_one_page_of_model_metadata
    if via_stat_route:
        fetch = _get_model_stat
        fetch_kwargs["deadline"] = deadline
    try:
        meta = await _run_in_lookup_thread(fetch, **fetch_kwargs)
    except (RetryError, ModelRetrievalError, OSError) as exc:
        raise _server_error(exc) from exc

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


async def _run_in_lookup_thread(fetch: Callable[..., Any], **kwargs: Any) -> Any:
    call = functools.partial(contextvars.copy_context().run, fetch, **kwargs)
    job = _lookup_executor.submit(call)
    result = await asyncio.wrap_future(job)

    return result


def _server_error(error: Exception) -> Exception:
    if isinstance(error, UnauthorizedModelAccessError):
        return PermissionError(str(error))
    if isinstance(error, ModelNotFoundError):
        return LookupError(str(error))

    return RuntimeError(str(error) or "Roboflow registry unreachable")


def registry_refusal_status(error: BaseException) -> Optional[int]:
    """Status of a registry refusal (402, 403 or 423) behind a lookup error.

    Args:
        error: What the lookup raised.

    Returns:
        The registry's status, or None when the error is no such refusal.
    """
    cause = error.__cause__
    if not isinstance(cause, _ACCESS_REFUSALS):
        return None

    return cause.status_code


def _reset_cache_for_tests() -> None:
    _cache.clear()
    _negative_cache.clear()
    _inflight.clear()
