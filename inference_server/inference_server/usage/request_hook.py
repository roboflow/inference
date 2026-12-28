"""One ``request`` usage row per request of a legacy-compatible route.

The hook also binds the request's ``UsageScope`` for the duration of the
handler, so the model calls and workflow runs made inside it record their own
``model``, ``workflows`` and ``workflow_block`` rows attributed to the request.
"""

import functools
import json
import logging
import re
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Dict, Iterator, Optional

from fastapi import Request

from inference_sdk.config import (
    execution_id,
    outbound_service_secret,
    usage_source_tags,
)
from inference_server import configuration
from inference_server.hosted.common import (
    _coerce_optional_bool,
    service_secret_is_valid,
)
from inference_server.legacy.common import resolve_api_key, usage_api_key_for
from inference_server.legacy.errors import add_redaction_values, server_error_status
from inference_server.middlewares.model_load import REQUESTED_MODEL_ID
from inference_server.usage.rows import (
    UNKNOWN_RESOURCE_ID,
    USAGE_SCOPE,
    UsageScope,
    bound_scope,
    error_status_code,
    exception_error_details,
    execution_duration,
    failure_status_reported_by,
    workflow_steps,
)

logger = logging.getLogger(__name__)

REQUEST_CATEGORY = "request"
EXTERNAL_SOURCE = "external"
RESPONSE_ERROR_TYPE = "HTTPResponseError"
BODY_FIELDS = ("api_key", "model_id", "source", "source_info")
WORKFLOW_REQUEST_ARGUMENT = "workflow_request"
SOURCE_INFO_ARGUMENT = "source_info"
REQUEST_SOURCE_INFO_ARGUMENT = "request_source_info"
INHERITED_SOURCE_INFO_ORIGIN = "context"
BATCH_BILLING_CONTEXT_VERSION = "batch-v1"
BATCH_BILLING_MEDIA = ("image", "video")
# Same shape the batch service validates; the id is copied into usage rows.
BATCH_BILLING_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


class InvalidBatchBillingContextError(ValueError):
    """A batch billing context presented with a valid service secret is invalid."""


def report_request_usage(fn: Any) -> Any:
    """Record one ``request`` usage row for every call of a route handler.

    The row is recorded through the collector on ``request.app.state`` when
    the handler returns and when it raises an ``Exception``, which is then
    re-raised. Without a collector nothing is recorded. A failure while
    recording is logged and never changes the response, except an invalid
    authenticated batch billing context, which is raised before the handler
    runs. A handler without an ``inference_request`` argument is attributed
    from the JSON object in the
    request body (``api_key``, ``model_id``, ``source``, ``source_info``),
    except the catch-all route, which reads its image from the body. A
    workflow run handler (``workflow_request`` argument) is attributed to the
    workflow: the path's or the body's ``workflow_id``, ``None`` when the body
    has none; its row also carries the steps of a specification given in the
    body and, like the run, ignores the ``api_key`` query parameter. The
    ``source_info`` tag comes from the body before the query, except on a handler with a
    ``request_source_info`` argument, which copies the query into its body.
    Only a handler with a
    ``source_info`` argument, the catch-all route, reports the request's
    ``source_info`` as the row's service name, unless the query marks it
    inherited (``source_info_origin=context``). The billing intent is the
    handler's typed ``countinference`` argument, never the raw query, so a
    handler without that argument bills the request, except ``v2_infer``,
    which copies the billing middleware's decision onto the scope. While
    the handler runs, the request's usage scope is bound so nested rows inherit
    its key, billing intent and source tags; a request that opted out of
    billing with a valid service secret forwards the opt-out, and a request
    with source tags forwards those tags, to the remote steps it runs.

    Args:
        fn: Route handler called with the request as ``request``.

    Returns:
        The wrapped handler.
    """

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        request = _request_of(args, kwargs)
        collector = _collector_of(request)
        if collector is None:
            return await fn(*args, **kwargs)

        try:
            subject = await _subject_of(request, kwargs)
            scope = _scope_of(collector, request, kwargs, subject)
        except InvalidBatchBillingContextError:
            # Serving it unrecorded would make an authenticated batch call free.
            raise
        except Exception as failure:
            logger.debug(
                "Usage of the request was not recorded: %s", type(failure).__name__
            )
            return await fn(*args, **kwargs)

        started = time.perf_counter()
        with bound_scope(scope), _forwarded_opt_out(scope), _forwarded_source_tags(
            scope
        ):
            try:
                # A failed call's model rows report the status of a server error.
                with failure_status_reported_by(server_error_status):
                    response = await fn(*args, **kwargs)
            except Exception as error:
                _record(
                    request,
                    kwargs,
                    subject=subject,
                    scope=scope,
                    duration=time.perf_counter() - started,
                    error=error,
                )
                raise
        _record(
            request,
            kwargs,
            subject=subject,
            scope=scope,
            duration=time.perf_counter() - started,
            response=response,
        )

        return response

    return wrapper


def attribute_request_usage(request: Request, api_key: Optional[str]) -> None:
    """Attribute the usage of the running request to the key its route resolved.

    A route that resolves its key differently from the request's usage scope
    calls it, so the ``request`` row and the nested rows without a key of
    their own are attributed like the legacy server attributes them: to the
    key the request runs with, or to the ``Authorization`` header key when
    that key is empty.

    Args:
        request: Request the usage belongs to.
        api_key: Key the request runs with.
    """
    scope = USAGE_SCOPE.get()
    if scope is not None:
        scope.api_key = usage_api_key_for(request, api_key)


def _request_of(args: tuple, kwargs: Dict[str, Any]) -> Optional[Request]:
    for value in (kwargs.get("request"), *args, *kwargs.values()):
        if isinstance(value, Request):
            return value

    return None


def _collector_of(request: Optional[Request]) -> Optional[Any]:
    if request is None:
        return None
    try:
        return getattr(request.app.state, "usage_collector", None)
    except Exception:
        return None


@contextmanager
def _forwarded_opt_out(scope: UsageScope) -> Iterator[None]:
    if scope.billable:
        yield
        return

    token = outbound_service_secret.set(configuration.ROBOFLOW_SERVICE_SECRET)
    try:
        yield
    finally:
        outbound_service_secret.reset(token)


@contextmanager
def _forwarded_source_tags(scope: UsageScope) -> Iterator[None]:
    tags = {
        key: value
        for key, value in (("source", scope.source), ("source_info", scope.source_info))
        if value is not None
    }
    if not tags:
        yield
        return

    token = usage_source_tags.set(tags)
    try:
        yield
    finally:
        usage_source_tags.reset(token)


def _scope_of(
    collector: Any, request: Request, kwargs: Dict[str, Any], subject: Any
) -> UsageScope:
    query = request.query_params
    query_api_key = (
        None if WORKFLOW_REQUEST_ARGUMENT in kwargs else query.get("api_key")
    )
    api_key = usage_api_key_for(
        request,
        resolve_api_key(request, query_api_key, getattr(subject, "api_key", None)),
    )
    service_secret = query.get("service_secret")
    countinference = kwargs.get("countinference")
    scope = UsageScope(
        collector=collector,
        api_key=api_key,
        billable=not _non_billable_intent(countinference, service_secret),
        source=_source_tag(query, subject, "source"),
        source_info=_source_info_tag(query, subject, kwargs),
        service_secret=service_secret,
        exec_session_id=execution_id.get(),
        billing_context=batch_billing_context(
            query.get("billing_context"), service_secret
        ),
    )

    return scope


def batch_billing_context(raw: Any, service_secret: Any) -> Optional[str]:
    """Validate a batch billing context authenticated by the service secret.

    Validates and canonicalises like ``read_batch_billing_context`` of the
    legacy server. This stack honours the context on every route wrapped by
    ``report_request_usage``; the legacy server only on handlers that bind
    ``request``, such as the ``/{dataset_id}/{version_id}`` route the batch
    proxy calls.

    Args:
        raw: ``billing_context`` query parameter of the request.
        service_secret: ``service_secret`` query parameter of the request.

    Returns:
        Canonical JSON context, or None when the request carries no context
        or no valid service secret.

    Raises:
        InvalidBatchBillingContextError: The authenticated context is not a
            ``batch-v1`` context with an image or video media, a
            multiplier in (0, 1] and, when present, a well-formed ``jobId``.
    """
    if raw is None or not service_secret_is_valid(service_secret):
        return None

    try:
        context = json.loads(raw)
        media = context["media"]
        multiplier = context["multiplier"]
    except (ValueError, TypeError, KeyError, RecursionError):
        raise InvalidBatchBillingContextError(
            "Invalid authenticated batch billing context"
        ) from None
    # Comparisons reject NaN and infinities without converting huge integers.
    valid = (
        context.get("version") == BATCH_BILLING_CONTEXT_VERSION
        and media in BATCH_BILLING_MEDIA
        and type(multiplier) in (int, float)
        and 0 < multiplier <= 1
    )
    job_id = context.get("jobId")
    job_id_valid = job_id is None or (
        isinstance(job_id, str) and BATCH_BILLING_JOB_ID.fullmatch(job_id) is not None
    )
    if not valid or not job_id_valid:
        raise InvalidBatchBillingContextError(
            "Invalid authenticated batch billing context"
        )

    fields = {
        "media": media,
        "multiplier": multiplier,
        "version": BATCH_BILLING_CONTEXT_VERSION,
    }
    if job_id is not None:
        # Usage is aggregated per context, so the id keeps each job's usage apart.
        fields["jobId"] = job_id

    canonical = json.dumps(fields, sort_keys=True)

    return canonical


def _record(
    request: Request,
    kwargs: Dict[str, Any],
    *,
    subject: Any,
    scope: UsageScope,
    duration: float,
    error: Optional[Exception] = None,
    response: Any = None,
) -> None:
    try:
        if error is not None:
            add_redaction_values(scope.api_key, scope.service_secret)
            error_details = exception_error_details(
                error, (scope.api_key, scope.service_secret), category=REQUEST_CATEGORY
            )
        else:
            error_details = _response_error_details(response)
        row = _row(
            request,
            kwargs,
            subject=subject,
            scope=scope,
            duration=duration,
            error_details=error_details,
        )
        scope.collector.record_usage(**row)
    except Exception as failure:
        logger.debug(
            "Usage of the request was not recorded: %s", type(failure).__name__
        )


async def _subject_of(request: Request, kwargs: Dict[str, Any]) -> Any:
    inference_request = kwargs.get("inference_request")
    if inference_request is not None or "dataset_id" in kwargs:
        return inference_request
    if WORKFLOW_REQUEST_ARGUMENT in kwargs:
        return kwargs[WORKFLOW_REQUEST_ARGUMENT]
    try:
        body = await request.json()
    except Exception:
        return None
    if not isinstance(body, dict):
        return None

    return SimpleNamespace(
        **{
            field: body[field] if isinstance(body.get(field), str) else None
            for field in BODY_FIELDS
        }
    )


def _row(
    request: Request,
    kwargs: Dict[str, Any],
    *,
    subject: Any,
    scope: UsageScope,
    duration: float,
    error_details: Dict[str, Any],
) -> Dict[str, Any]:
    specification = None
    if WORKFLOW_REQUEST_ARGUMENT in kwargs:
        specification = getattr(subject, "specification", None)

    details: Dict[str, Any] = {}
    if configuration.DEDICATED_DEPLOYMENT_ID:
        details["dedicated_deployment_id"] = configuration.DEDICATED_DEPLOYMENT_ID
    if configuration.DEVICE_ID:
        details["device_id"] = configuration.DEVICE_ID
    if isinstance(specification, dict):
        details["steps"] = workflow_steps(specification)
    if scope.source is not None:
        details["source"] = scope.source
    model_id = getattr(subject, "model_id", None)
    if isinstance(model_id, str) and model_id.startswith("sam3/"):
        details["execution_mode"] = configuration.SAM3_EXEC_MODE
    if scope.source_info is not None:
        details["source_info"] = scope.source_info
    if scope.billing_context is not None:
        details["billing_context"] = scope.billing_context
    details.update(error_details)

    row = {
        "api_key": scope.api_key or "",
        "category": REQUEST_CATEGORY,
        "resource_id": _resource_id(kwargs, subject),
        "resource_details": details,
        "frames": 1,
        "execution_duration": execution_duration(duration),
        "billable": scope.billable,
        "error_type": error_details.get("error_type"),
        "error_status_code": error_details.get("error_status_code"),
        "roboflow_service_name": _service_name(request, kwargs, scope),
        "roboflow_internal_secret": scope.service_secret,
    }

    return row


def _service_name(
    request: Request, kwargs: Dict[str, Any], scope: UsageScope
) -> Optional[str]:
    if SOURCE_INFO_ARGUMENT not in kwargs:
        return None
    if request.query_params.get("source_info_origin") == INHERITED_SOURCE_INFO_ORIGIN:
        return None

    return scope.source_info


def _non_billable_intent(countinference: Any, service_secret: Any) -> bool:
    if _coerce_optional_bool(countinference) is not False:
        return False

    valid = service_secret_is_valid(service_secret)

    return valid


def _meaningful_source(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value or value == EXTERNAL_SOURCE:
        return None

    return value


def _source_tag(query: Any, subject: Any, key: str) -> Optional[str]:
    tag = _meaningful_source(query.get(key))
    if tag is None:
        tag = _meaningful_source(getattr(subject, key, None))

    return tag


def _source_info_tag(query: Any, subject: Any, kwargs: Dict[str, Any]) -> Optional[str]:
    if REQUEST_SOURCE_INFO_ARGUMENT in kwargs:
        return _source_tag(query, subject, "source_info")

    tag = _meaningful_source(getattr(subject, "source_info", None))
    if tag is None:
        tag = _meaningful_source(query.get("source_info"))

    return tag


def _resource_id(kwargs: Dict[str, Any], subject: Any) -> str:
    if WORKFLOW_REQUEST_ARGUMENT in kwargs:
        workflow_id = kwargs.get("workflow_id") or getattr(
            subject, "workflow_id", UNKNOWN_RESOURCE_ID
        )
        return str(workflow_id) or UNKNOWN_RESOURCE_ID
    model_id = getattr(subject, "model_id", None)
    if model_id is not None:
        return str(model_id)
    if "dataset_id" in kwargs and "version_id" in kwargs:
        if kwargs["version_id"]:
            return f"{kwargs['dataset_id']}/{kwargs['version_id']}"
        return str(kwargs["dataset_id"])
    requested = REQUESTED_MODEL_ID.get()
    if requested is not None:
        return requested[1]

    return UNKNOWN_RESOURCE_ID


def _response_error_details(response: Any) -> Dict[str, Any]:
    status_code = error_status_code(response)
    if status_code is None:
        return {}

    details = {
        "error": (
            f"{RESPONSE_ERROR_TYPE}{status_code}: response returned status "
            f"{status_code}"
        ),
        "error_type": RESPONSE_ERROR_TYPE,
        "error_status_code": status_code,
    }

    return details
