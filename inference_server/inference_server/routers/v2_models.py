"""v2 model endpoints — /v2/models/*"""

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, Depends, Request, Response

from inference_server.auth import extract_bearer
from inference_server.dependencies import get_model_manager
from inference_server.errors import REFUSAL_NO_ROOM, error_response, refusal_headers
from inference_server.framework.dispatch import (
    handle_model_inference_request,
    model_access_refused_response,
)
from inference_server.framework.entities import CommonRequestParams
from inference_server.framework.model_stat import (
    model_family_actions,
    stat_model_details_while_checking_auth,
)
from inference_server.framework.registry import (
    DYNAMIC_MODELS_HANDLERS,
    supported_actions_for,
)
from inference_server.hosted.assume_identity import enforce_credits_verification
from inference_server.middlewares.model_load import record_model_load
from inference_server.routing import has_capability_marker
from inference_server.usage.request_hook import (
    attribute_request_usage,
    report_request_usage,
)
from inference_server.usage.rows import USAGE_SCOPE

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v2/models")

_V2_TODO = Response(
    status_code=501,
    content=b'{"error_code":"NOT_IMPLEMENTED","description":"endpoint not yet implemented"}',
    media_type="application/json",
)


def _bearer_token(request: Request) -> str:
    return extract_bearer(request.headers.get("authorization", ""))


def _usage_subject(request: Request) -> SimpleNamespace:
    return SimpleNamespace(model_id=request.query_params.get("model_id") or None)


def _unknown_model_response() -> Response:
    return error_response(404, "MODEL_NOT_FOUND", "unknown model_id")


# ---------------------------------------------------------------------------
# POST /v2/models/infer
# ---------------------------------------------------------------------------


@router.post("/infer")
@report_request_usage
async def v2_infer(
    request: Request,
    api_key: str = Depends(_bearer_token),
    mm: Any = Depends(get_model_manager),
    # The usage hook attributes the row to this and never reads the body.
    inference_request: SimpleNamespace = Depends(_usage_subject),
) -> Response:
    """v2 model inference — structured JSON response with typed predictions."""
    attribute_request_usage(request, api_key)
    scope = USAGE_SCOPE.get()
    if scope is not None:
        scope.billable = enforce_credits_verification.get()
    dispatched = await handle_model_inference_request(request, mm)
    if dispatched is not None:
        return dispatched
    model_type = request.query_params.get("model_id", "")
    return error_response(
        501,
        "NOT_IMPLEMENTED",
        f"no handler registered for resolved model_type of model_id={model_type!r}",
    )


# ---------------------------------------------------------------------------
# GET /v2/models/interface
# ---------------------------------------------------------------------------


@router.get("/interface")
async def v2_model_interface(
    request: Request,
    api_key: str = Depends(_bearer_token),
    mm: Any = Depends(get_model_manager),
) -> Response:
    """Discover model interface — supported actions, params, output schemas.

    Resolution order:
      1. Ask the proxy for the loaded-model interface. Cheap, in-memory.
      2. Resolve the task_type via the Roboflow registry (TTL-cached), the
         lookup HTTP dispatch uses. Only actions with a v2 HTTP handler for
         it are advertised: a loaded model reports their runtime specs, an
         unloaded one the static handler interface — no load required.
    """
    model_id = request.query_params.get("model_id", "")
    if not model_id:
        return error_response(400, "MISSING_PARAM", "model_id query param required")
    if has_capability_marker(model_id):
        return _unknown_model_response()

    try:
        loaded = await mm.interface(model_id)
    except RuntimeError:
        loaded = None
    except Exception:
        return error_response(503, "STATS_UNAVAILABLE", "could not reach model manager")

    common = CommonRequestParams(model_id=model_id, api_key=api_key)
    registry_response = await _interface_from_registry(common, loaded)
    if registry_response is not None:
        return registry_response

    return error_response(
        404,
        "MODEL_NOT_LOADED",
        f"model {model_id!r} not loaded and no static interface registered",
        follow_up="load the model first via POST /v2/models/load",
    )


def _with_http_output_schema(model_type: str, action: str, spec: dict) -> dict:
    output_schema = (
        DYNAMIC_MODELS_HANDLERS[(model_type, action)].interface_provider().output_schema
    )
    described = {
        **spec,
        "response_type": output_schema.get("type"),
        "output_schema": output_schema,
    }

    return described


async def _interface_from_registry(
    common: CommonRequestParams,
    loaded: dict | None = None,
) -> Response | None:
    """Advertise the actions v2 HTTP dispatch serves for the model.

    The model manager also lists in-process actions, such as the Workflow
    bridge's, that have no HTTP handler; dispatch rejects those, so a loaded
    model advertises none of them. When the registry cannot resolve the
    model, the loaded metadata is not returned: the answer is the 404 an
    unloaded model gets. When the registry is unavailable, loaded and
    unloaded models alike get the retryable 503 infer answers.
    An unloaded model advertises its family's actions; when the family
    cannot be known without loading, the task type's, marked by
    ``actions_scope``.
    """
    family = None
    try:
        stat = await stat_model_details_while_checking_auth(common)
        model_type = stat.task_type
        family = model_family_actions(model_type, stat.model_architecture)
    except PermissionError as exc:
        logger.warning("Permission error: %s", exc)
        return error_response(401, "UNAUTHORIZED", "invalid api key")
    except LookupError:
        model_type = None
        loaded = None
    except RuntimeError as exc:
        refused = model_access_refused_response(exc)
        if refused is not None:
            return refused

        return error_response(
            503,
            "REGISTRY_UNAVAILABLE",
            "model registry unreachable",
            follow_up="retry shortly",
        )

    actions = supported_actions_for(model_type) if model_type else []
    if loaded is not None:
        loaded_actions = loaded.get("actions") or {}
        body = {
            **loaded,
            "actions": {
                action: _with_http_output_schema(model_type, action, spec)
                for action, spec in loaded_actions.items()
                if action in actions
            },
        }
    elif actions:
        if family is not None:
            actions = [action for action in actions if action in family]
        actions_payload: dict[str, dict] = {}
        for action in actions:
            desc = DYNAMIC_MODELS_HANDLERS.get((model_type, action))
            if desc is None:
                continue
            interface = desc.interface_provider()
            actions_payload[action] = {
                "task": interface.task,
                "params": interface.params,
                "output_schema": interface.output_schema,
            }
        body = {
            "model_id": common.model_id,
            "model_type": model_type,
            "actions": actions_payload,
        }
        if family is None:
            body["actions_scope"] = "task_type"
    else:
        return None

    return Response(
        content=json.dumps(body).encode(),
        media_type="application/json",
    )


# ---------------------------------------------------------------------------
# GET /v2/models/compatibility
# ---------------------------------------------------------------------------


@router.get("/compatibility")
async def v2_model_compatibility() -> Response:
    """Discover models compatible with current server configuration.

    TODO: Query model registry for packages matching server runtime.
    """
    return _V2_TODO


# ---------------------------------------------------------------------------
# GET /v2/models (list)
# ---------------------------------------------------------------------------


@router.get("")
async def v2_list_models(
    mm: Any = Depends(get_model_manager),
) -> Response:
    """List currently loaded models with state, device, queue depth."""
    try:
        stats = await mm.stats()
    except Exception:
        return error_response(503, "STATS_UNAVAILABLE", "could not reach model manager")

    models = stats.get("models", {})
    return Response(
        content=json.dumps({"models": models}).encode(),
        media_type="application/json",
    )


# ---------------------------------------------------------------------------
# POST /v2/models/load
# ---------------------------------------------------------------------------


@router.post("/load")
async def v2_load_model(
    request: Request,
    api_key: str = Depends(_bearer_token),
    mm: Any = Depends(get_model_manager),
) -> Response:
    """Load specified model."""
    model_id = request.query_params.get("model_id", "")
    if not model_id:
        return error_response(400, "MISSING_PARAM", "model_id query param required")
    if has_capability_marker(model_id):
        return _unknown_model_response()

    record_model_load(model_id, cold_start=False, load_time_s=0.0)
    try:
        result = await mm.load(model_id, api_key)
    except asyncio.TimeoutError:
        return error_response(504, "TIMEOUT", "load request timeout")
    except Exception:
        logger.exception("v2 load proxy error for '%s'", model_id)
        return error_response(503, "PROXY_ERROR", "model manager unreachable")

    if result[0] == "server_full":
        return error_response(
            503,
            "SERVER_BUSY",
            "no capacity, try again",
            follow_up="retry after Retry-After seconds",
            headers=refusal_headers(result[1], refusal=REFUSAL_NO_ROOM),
        )
    if result[0] != "ok":
        return error_response(500, "LOAD_FAILED", "model load failed")
    return Response(
        content=json.dumps({"model_id": model_id, "status": "loaded"}).encode(),
        media_type="application/json",
    )


# ---------------------------------------------------------------------------
# POST /v2/models/unload
# ---------------------------------------------------------------------------


@router.post("/unload")
async def v2_unload_model(
    request: Request,
    mm: Any = Depends(get_model_manager),
) -> Response:
    """Unload specified model."""
    model_id = request.query_params.get("model_id", "")
    if not model_id:
        return error_response(400, "MISSING_PARAM", "model_id query param required")
    if has_capability_marker(model_id):
        return _unknown_model_response()

    try:
        result = await mm.unload(model_id)
    except asyncio.TimeoutError:
        return error_response(504, "TIMEOUT", "unload request timeout")
    except Exception:
        logger.exception("v2 unload proxy error for '%s'", model_id)
        return error_response(503, "PROXY_ERROR", "model manager unreachable")

    if result[0] != "ok":
        return error_response(500, "UNLOAD_FAILED", "model unload failed")
    return Response(
        content=json.dumps({"model_id": model_id, "status": "unloaded"}).encode(),
        media_type="application/json",
    )


# ---------------------------------------------------------------------------
# DELETE /v2/models (unload all)
# ---------------------------------------------------------------------------


@router.delete("")
async def v2_unload_all(
    mm: Any = Depends(get_model_manager),
) -> Response:
    """Unload all models."""
    try:
        stats = await mm.stats()
    except Exception:
        return error_response(503, "STATS_UNAVAILABLE", "could not reach model manager")

    models = stats.get("models", {})
    errors = []
    for model_id in list(models.keys()):
        try:
            result = await mm.unload(model_id)
            if result[0] != "ok":
                errors.append(model_id)
        except asyncio.TimeoutError:
            errors.append(model_id)

    if errors:
        return Response(
            content=json.dumps({"status": "partial", "failed": errors}).encode(),
            media_type="application/json",
        )
    return Response(
        content=json.dumps({"status": "all_unloaded", "count": len(models)}).encode(),
        media_type="application/json",
    )
