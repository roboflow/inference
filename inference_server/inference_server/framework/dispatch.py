from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from fastapi import Request, Response
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from inference_models.errors import ModelInputError
from inference_server import configuration
from inference_server.auth import extract_bearer
from inference_server.errors import (
    REFUSAL_LOAD_TIMEOUT,
    REFUSAL_NO_ROOM,
    ClientDisconnected,
    PayloadTooLargeError,
    ServerBusyError,
    error_response,
    refusal_headers,
)
from inference_server.framework.entities import (
    CommonRequestParams,
    InputParseError,
    ServerHooks,
)
from inference_server.framework.model_proxy import needs_loaded_class_names
from inference_server.framework.model_stat import (
    ModelStat,
    model_default_action,
    registry_refusal_status,
    stat_model_details_while_checking_auth,
)
from inference_server.framework.registry import (
    DYNAMIC_MODELS_HANDLERS,
    has_handler_for_model_type,
    supported_actions_for,
)
from inference_server.legacy.errors import MODEL_ACCESS_ERROR_MESSAGES
from inference_server.middlewares.model_load import record_model_load
from inference_server.prometheus import measure_inference
from inference_server.routing import has_capability_marker, routing_key
from inference_server.usage.model_calls import (
    cached_class_names,
    cached_model_metadata,
    load_generation,
    loaded_model_metadata,
    model_labels,
    record_encoded_images_call,
)
from inference_server.usage.rows import USAGE_SCOPE

logger = logging.getLogger(__name__)


_RESERVED_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "model_id",
        "model_package_id",
        "action",
        "style",
        "response_style",
        "device",
        "image",
    }
)

_NON_MODEL_PARAMS: frozenset[str] = frozenset(
    {
        "self",
        "model",
        "model_id",
        "action",
        "raw_input",
        "validate",
        "serialize",
        "wire_marshalling",
        "timing",
        "api_key",
        "countinference",
        "service_secret",
        "stream_pipeline_context_id",
        "stream_pipeline_producer_id",
    }
)

_MODEL_ACCESS_ERROR_CODES: dict[int, str] = {
    402: "PAYMENT_REQUIRED",
    403: "FORBIDDEN",
    423: "USAGE_PAUSED",
}

_COERCIBLE_QUERY_TYPES: frozenset[str] = frozenset(
    {"str", "int", "float", "bool", "list", "list[str]", "confidence"}
)

_CONFIDENCE_MODES: tuple[str, ...] = ("best", "default")

_JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "int": int,
    "float": (int, float),
    "bool": bool,
}


def _bearer_token(request: Request) -> str:
    return extract_bearer(request.headers.get("authorization", ""))


def decode_common_request_params(request: Request) -> CommonRequestParams:
    qp = request.query_params
    extra: dict[str, Any] = {}
    for key in qp.keys():
        if key in _RESERVED_QUERY_KEYS:
            continue
        values = qp.getlist(key)
        extra[key] = values[0] if len(values) == 1 else values

    response_style = qp.get("response_style") or qp.get("style") or "compact"
    return CommonRequestParams(
        model_id=qp.get("model_id", ""),
        api_key=_bearer_token(request),
        action=qp.get("action") or "",
        response_style=response_style,
        model_package_id=qp.get("model_package_id") or None,
        device=qp.get("device", ""),
        extra=extra,
    )


def _apply_param_defaults(params_spec: dict, params: dict) -> None:
    """Fill params absent from the request with interface-declared defaults."""
    for name, spec in params_spec.items():
        if name not in params and "default" in spec:
            params[name] = spec["default"]


def _carries_required_params(params_spec: dict, params: dict) -> bool:
    required = [
        name
        for name, spec in params_spec.items()
        if spec.get("required") and spec.get("type", "str") != "image"
    ]
    carried = bool(required) and all(name in params for name in required)

    return carried


def _validate_action_params(params_spec: dict, params: dict) -> Response | None:
    for name, spec in params_spec.items():
        type_name = spec.get("type", "str")
        if name not in params:
            if spec.get("required") and type_name != "image":
                return error_response(
                    400,
                    "MISSING_PARAM",
                    f"required param missing: {name}",
                )
            continue
        if type_name not in _COERCIBLE_QUERY_TYPES:
            continue
        try:
            params[name] = _coerce_param(params[name], type_name)
        except ValueError as exc:
            logger.warning("Invalid param: %s", exc)
            expected = (
                "a number, 'best' or 'default'"
                if type_name == "confidence"
                else type_name
            )
            return error_response(
                400,
                "INVALID_PARAM",
                f"param {name!r} must be {expected}",
            )
    return None


def _coerce_param(value: Any, type_name: str) -> Any:
    if value is None:
        return value
    if type_name == "confidence":
        if isinstance(value, str) and value in _CONFIDENCE_MODES:
            return value
        type_name = "float"
    if type_name in ("list", "list[str]"):
        items = [value] if isinstance(value, str) else value
        if not isinstance(items, list):
            raise ValueError(f"expected {type_name}, got {type(value).__name__}")
        if type_name == "list[str]" and not all(isinstance(i, str) for i in items):
            raise ValueError("expected a list of strings")

        return items
    if isinstance(value, str):
        parsed = _parse_text_param(value, type_name)

        return parsed
    if not isinstance(value, _JSON_TYPES[type_name]) or (
        isinstance(value, bool) and type_name != "bool"
    ):
        raise ValueError(f"expected {type_name}, got {type(value).__name__}")
    if type_name == "float":
        try:
            converted = float(value)
        except OverflowError as exc:
            raise ValueError("value is out of float range") from exc

        return converted

    return value


def _parse_text_param(raw: str, type_name: str) -> Any:
    if type_name == "str":
        return raw
    if type_name == "int":
        return int(raw)
    if type_name == "float":
        return float(raw)
    if type_name == "bool":
        low = raw.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise ValueError(f"expected bool, got {raw!r}")
    raise ValueError(f"unknown type {type_name!r}")


def _cap_request_body(request: Request, max_bytes: int) -> Request:
    inner = request.receive
    total = 0

    async def receive():
        nonlocal total
        message = await inner()
        if message["type"] == "http.request":
            total += len(message.get("body", b""))
            if total > max_bytes:
                raise PayloadTooLargeError(
                    f"request body exceeds {max_bytes} byte limit"
                )
        return message

    return Request(request.scope, receive)


def model_access_refused_response(error: BaseException) -> Response | None:
    """Answer a registry refusal with the status the legacy routes answer.

    Args:
        error: What the registry lookup raised.

    Returns:
        The answer, or None when the error is no registry refusal.
    """
    status_code = registry_refusal_status(error)
    if status_code is None:
        return None

    response = error_response(
        status_code,
        _MODEL_ACCESS_ERROR_CODES[status_code],
        MODEL_ACCESS_ERROR_MESSAGES[status_code],
    )

    return response


async def handle_model_inference_request(
    request: Request, proxy: Any
) -> Response | None:
    try:
        response = await _handle_model_inference_request(request, proxy)
    except HTTPException:
        raise
    except Exception:
        ref = uuid.uuid4().hex[:8]
        logger.exception("[dispatch] request failed (ref %s)", ref)
        response = error_response(
            500, "INTERNAL_ERROR", f"internal server error (ref {ref})"
        )

    return response


async def _handle_model_inference_request(
    request: Request, proxy: Any
) -> Response | None:
    common = decode_common_request_params(request)
    if not common.model_id:
        return error_response(400, "MISSING_PARAM", "model_id query param required")
    if common.response_style not in ("compact", "rich"):
        return error_response(
            400, "INVALID_PARAM", "response_style must be 'compact' or 'rich'"
        )
    if "memory_estimate_selection" in request.query_params:
        return error_response(
            400,
            "INVALID_PARAM",
            "memory_estimate_selection is configured by the server",
        )
    if common.model_package_id is not None:
        return error_response(400, "INVALID_PARAM", "model_package_id is not supported")
    if has_capability_marker(common.model_id):
        return error_response(404, "MODEL_NOT_FOUND", "unknown model_id")

    max_body = configuration.MAX_BODY_BYTES
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > max_body:
        return error_response(
            413,
            "PAYLOAD_TOO_LARGE",
            f"request body exceeds {max_body} byte limit",
        )
    request = _cap_request_body(request, max_body)

    try:
        stat = await stat_model_details_while_checking_auth(common)
    except PermissionError as exc:
        # The registry's wording can carry request details, so it is logged
        # rather than returned.
        logger.warning("Model access denied: %s", exc)
        return error_response(401, "UNAUTHORIZED", "invalid api key")
    except LookupError as exc:
        logger.warning("Model not found: %s", exc)
        return error_response(404, "MODEL_NOT_FOUND", "unknown model_id")
    except RuntimeError as exc:
        logger.warning(
            "Runtime error when calling stat_model_details_while_checking_auth: %s", exc
        )
        refused = model_access_refused_response(exc)
        if refused is not None:
            return refused

        return error_response(
            503,
            "REGISTRY_UNAVAILABLE",
            "model registry unreachable",
            follow_up="retry shortly",
        )

    model_type = stat.task_type
    task_default = None if common.action else stat.default_action
    action = common.action or model_default_action(stat)
    common.action = action

    description = DYNAMIC_MODELS_HANDLERS.get((model_type, action))
    if description is None:
        if has_handler_for_model_type(model_type):
            return error_response(
                400,
                "INVALID_ACTION",
                f"action={action!r} not supported for model_type={model_type!r}",
                follow_up=f"supported actions: {supported_actions_for(model_type)}",
            )
        return None

    server_hooks = ServerHooks(request=request, common=common)

    try:
        input_data = await description.input_parser(request, common)
    except InputParseError as exc:
        return exc.response
    except PayloadTooLargeError as exc:
        logger.warning("Payload too large: %s", exc)
        return error_response(
            413, "PAYLOAD_TOO_LARGE", f"request body exceeds {max_body} byte limit"
        )
    except ClientDisconnect:
        logger.debug("[dispatch] client disconnected during body read")
        return Response(status_code=499)

    params = input_data.setdefault("params", {})
    if "memory_estimate_selection" in params:
        return error_response(
            400,
            "INVALID_PARAM",
            "memory_estimate_selection is configured by the server",
        )
    for name in _NON_MODEL_PARAMS:
        params.pop(name, None)
    task_default_description = DYNAMIC_MODELS_HANDLERS.get((model_type, task_default))
    if task_default_description is not None and _carries_required_params(
        task_default_description.interface_provider().params, params
    ):
        action = common.action = task_default
        description = task_default_description
    params_spec = description.interface_provider().params
    err = _validate_action_params(params_spec, params)
    if err is not None:
        return err
    _apply_param_defaults(params_spec, input_data["params"])

    record_model_load(common.model_id, cold_start=False, load_time_s=0.0)
    load = proxy.ensure_loaded
    workload_args = {}
    if (model_type, action) == ("instance-segmentation", "infer"):
        load_with_workload = getattr(proxy, "ensure_loaded_for_request", None)
        if load_with_workload is not None:
            load = load_with_workload
            workload_args = {
                "images": input_data["images"],
                "params": params,
            }
    status = await load(
        common.model_id, api_key=common.api_key, device=common.device, **workload_args
    )
    if status[0] == "load_timeout":
        return error_response(
            503,
            "MODEL_LOADING",
            "model loading, try again shortly",
            follow_up="retry after Retry-After seconds",
            headers=refusal_headers(status[1], refusal=REFUSAL_LOAD_TIMEOUT),
        )
    if status[0] == "server_full":
        return error_response(
            503,
            "SERVER_BUSY",
            "no capacity, try again",
            follow_up="retry after Retry-After seconds",
            headers=refusal_headers(status[1], refusal=REFUSAL_NO_ROOM),
        )
    if status[0] == "error":
        # Only the structured coverage result has a public diagnostic. Other load
        # failures can include backend diagnostics and keep their generic response.
        if len(status) == 3 and isinstance(status[2], bytes):
            try:
                failure = json.loads(status[2])
            except (ValueError, UnicodeDecodeError):
                failure = None
            if (
                isinstance(failure, dict)
                and failure.get("status") == "failure"
                and isinstance(failure.get("error"), dict)
                and failure["error"].get("code") == "outside_profile_envelope"
            ):
                return error_response(
                    422,
                    "outside_profile_envelope",
                    "The requested workload or range is outside published memory coverage",
                )
        return error_response(500, "LOAD_FAILED", "model load failed")

    needs_class_names = needs_loaded_class_names(description.output_serializer)
    generation = load_generation(proxy, common.model_id)
    try:
        prediction = await _run_handler(
            description,
            action,
            input_data,
            proxy,
            server_hooks,
            stat,
        )
    except PayloadTooLargeError as exc:
        logger.warning("Payload too large: %s", exc)
        return error_response(413, "PAYLOAD_TOO_LARGE", "payload too large")
    except ServerBusyError as exc:
        return error_response(
            503,
            "SERVER_BUSY",
            "no capacity, try again",
            follow_up="retry in 1s",
            headers=refusal_headers(1, refusal=exc.refusal),
        )
    except ValueError as exc:
        logger.warning("Invalid param: %s", exc)
        return error_response(400, "INVALID_PARAM", "invalid input")
    except ModelInputError as exc:
        logger.warning("Model input error: %s", exc)
        return error_response(400, "INVALID_PARAM", "invalid model input")
    except asyncio.TimeoutError:
        return error_response(504, "TIMEOUT", "inference timeout")
    except ClientDisconnected:
        return Response(status_code=499)
    except RuntimeError as exc:
        # Full error logged with a correlation id; clients get the id only —
        # backend error text can contain internal paths / stack fragments.
        ref = uuid.uuid4().hex[:8]
        logger.error("[dispatch] inference failed (ref %s): %s", ref, exc)
        return error_response(500, "INFERENCE_FAILED", f"inference failed (ref {ref})")

    if needs_class_names:
        # Recording the model call already waited for the model's metadata.
        if USAGE_SCOPE.get() is None:
            await loaded_model_metadata(proxy, common.model_id)
        if load_generation(proxy, common.model_id) == generation:
            common.loaded_class_names = cached_class_names(common.model_id, generation)

    return description.output_serializer(prediction, common)


async def _run_handler(
    description: Any,
    action: str,
    input_data: dict,
    proxy: Any,
    hooks: ServerHooks,
    stat: ModelStat,
) -> Any:
    common = hooks.common
    images = input_data.get("images") or []
    started = time.perf_counter()
    try:
        with measure_inference(
            routing_key(common.model_id), responses=max(len(images), 1)
        ):
            prediction = await description.handler(action, input_data, proxy, hooks)
    except BaseException as error:
        await _record_model_call(
            stat, proxy, common, images, time.perf_counter() - started, error
        )
        raise
    await _record_model_call(
        stat,
        proxy,
        common,
        images,
        time.perf_counter() - started,
        None,
    )

    return prediction


async def _record_model_call(
    stat: ModelStat,
    proxy: Any,
    common: CommonRequestParams,
    images: list,
    duration: float,
    error: BaseException | None,
) -> None:
    if USAGE_SCOPE.get() is None:
        return
    metadata = cached_model_metadata(common.model_id)
    cancellation = None
    # A cancelled call is recorded without waiting for the labels.
    if error is None or isinstance(error, Exception):
        try:
            metadata = await loaded_model_metadata(proxy, common.model_id)
        except asyncio.CancelledError as cancelled:
            cancellation = cancelled

    try:
        labels = model_labels(stat, metadata)
    except Exception as failure:
        logger.debug("Model labels were not read: %s", type(failure).__name__)
        metadata = None
        labels = model_labels(stat, None)
    record_encoded_images_call(
        labels,
        common.model_id,
        api_key=common.api_key,
        images=images,
        labels_known=metadata is not None,
        duration=duration,
        error=error,
    )
    if cancellation is not None:
        raise cancellation
