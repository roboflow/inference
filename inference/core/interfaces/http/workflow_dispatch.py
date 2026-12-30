"""Admission policy for delegated workflow requests.

The legacy and standalone servers ship independently. Keep their copies in sync
with the parity test in inference_server/tests/unit_tests/hosted.
"""

import re
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

from starlette.datastructures import Headers, QueryParams
from starlette.routing import Match

_OPERATIONS = {
    "/workflows/run": "run",
    "/workflows/blocks/describe": "describe",
    "/initialise_webrtc_worker": "stream",
    "/sam3/concept_segment": "sam3/concept_segment",
    "/sam3/visual_segment": "sam3/visual_segment",
}
_NON_BILLABLE = {"describe", "sam3/concept_segment", "sam3/visual_segment"}
_GRANT_PATTERN = re.compile(r"wfgr_[a-zA-Z0-9_.-]+")
_MANAGED_WORKFLOW_POSTS = {
    "apiproxy/anthropic",
    "apiproxy/gemini",
    "apiproxy/gemini/decisions",
    "apiproxy/google_vision_ocr",
    "apiproxy/openai",
    "apiproxy/openai/decisions",
    "apiproxy/openai/v2",
    "apiproxy/openrouter",
    "apiproxy/xai",
}


def workflow_service_headers(
    *,
    grant: str,
    secret: Optional[str],
    method: str,
    api_base_url: str,
    url: str,
    wrapped_url: str,
    verify_ssl: bool,
) -> Optional[dict]:
    """Keep a grant and its service proof on direct, approved platform calls.

    Args:
        grant: Delegated workflow credential.
        secret: Validated internal service secret.
        method: HTTP request method.
        api_base_url: Configured platform origin.
        url: Request URL before any gateway rewrite.
        wrapped_url: Actual outbound URL.
        verify_ssl: Whether the caller verifies TLS certificates.

    Returns:
        Both headers, or None when the caller must refuse the request.
    """
    try:
        base = urlsplit(api_base_url)
        target = urlsplit(url)
    except ValueError:
        return None
    prefix = api_base_url.rstrip("/") + "/"
    if (
        not secret
        or not verify_ssl
        or base.scheme != "https"
        or not base.hostname
        or base.username is not None
        or base.query
        or base.fragment
        or url != wrapped_url
        or not url.startswith(prefix)
        or target.fragment
        or "api_key" in QueryParams(target.query)
        or not _GRANT_PATTERN.fullmatch(grant)
    ):
        return None

    path = target.path[len(base.path.rstrip("/")) + 1 :]
    if method == "POST":
        allowed = path in _MANAGED_WORKFLOW_POSTS
    else:
        allowed = method == "GET" and (
            path
            in {"", "models/v1/external/stat", "getWeights", "serverless/getWeights"}
            or re.fullmatch(
                r"(?:serverless/)?(?:ort|core_model)/[\w-][\w.-]*/[\w-][\w.-]*",
                path,
                re.ASCII,
            )
        )
    if not allowed:
        return None

    return {
        "Authorization": f"Bearer {grant}",
        "X-Roboflow-Internal-Service-Secret": secret,
    }


def inspect_dispatch_body(scope: Mapping[str, Any]) -> bool:
    """Check whether FastAPI could materialize a credential from the body.

    Args:
        scope: ASGI request before routing.

    Returns:
        True for JSON body candidates, excluding the SDK's raw image endpoint.
    """
    headers = Headers(raw=scope.get("headers", []))
    media_type = headers.get("content-type", "").partition(";")[0].strip().lower()
    if (
        media_type
        and media_type != "application/json"
        and not (media_type.startswith("application/") and media_type.endswith("+json"))
    ):
        return False
    if headers.get("content-length") == "0":
        return False
    if (
        not media_type
        and scope["method"] == "GET"
        and not ("content-length" in headers or "transfer-encoding" in headers)
    ):
        return False

    # The SDK labels raw image bytes as JSON. Check the first matching route
    # so a more specific endpoint with the same number of segments still wins.
    if scope["path"].count("/") == 2:
        for route in getattr(scope.get("app"), "routes", ()):
            # FastAPI 0.137+ keeps included routers wrapped. Match the effective
            # paths, including router prefixes, in registration order.
            contexts = getattr(route, "effective_route_contexts", None)
            for candidate in contexts() if contexts else (route,):
                match, _ = candidate.matches(scope)
                if match == Match.FULL:
                    path = getattr(candidate, "path_format", None)
                    return path != "/{dataset_id}/{version_id}"

    return True


def has_workflow_credential(scope: Mapping[str, Any], body: Mapping[str, Any]) -> bool:
    """Look for a delegated credential even if another key would take precedence.

    Args:
        scope: Original HTTP request.
        body: Parsed JSON fields.

    Returns:
        Whether to require a fresh workflow decision.
    """
    key = body.get("api_key")
    if isinstance(key, str) and key.startswith("wfgr_"):
        return True

    headers = Headers(raw=scope.get("headers", []))
    if "x-roboflow-workflow-dispatch" in headers:
        return True
    if any(
        value.partition(" ")[2].strip().startswith("wfgr_")
        for value in headers.getlist("authorization")
    ):
        return True

    query = scope.get("query_string", b"")
    return bool(query) and any(
        key.startswith("wfgr_") for key in QueryParams(query).getlist("api_key")
    )


@dataclass(frozen=True)
class WorkflowDispatch:
    credential: str = field(repr=False)
    workflow_id: str
    operation: str

    @property
    def billable(self) -> bool:
        return self.operation not in _NON_BILLABLE

    @property
    def headers(self) -> Mapping[str, str]:
        return {
            "Authorization": f"Bearer {self.credential}",
            "X-Roboflow-Workflow-Id": self.workflow_id,
            "X-Roboflow-Workflow-Operation": self.operation,
        }

    def approved(self, payload: Mapping[str, Any]) -> bool:
        """Check the platform's decision without interpreting the opaque token.

        Args:
            payload: Fresh JSON response from the authenticated usage check.

        Returns:
            Whether the issuer approved this operation for this workflow.
        """
        grant = payload.get("workflowGrant")
        if not isinstance(grant, dict):
            return False

        expiry = grant.get("expiresAt")
        return (
            grant.get("workflowId") == self.workflow_id
            and grant.get("operation") == self.operation
            and isinstance(expiry, int)
            and expiry > time.time()
            and (not self.billable or payload.get("underCap") is True)
        )


def resolve_dispatch(
    *,
    scope: Mapping[str, Any],
    credential: str,
    body: Mapping[str, Any],
    non_billable: bool,
) -> Optional[WorkflowDispatch]:
    """Bind a trusted dispatch to the actual route and the saved workflow.

    Args:
        scope: Original ASGI request after verifying the dispatcher's service proof.
        credential: Sole credential in the request.
        body: Parsed JSON payload.
        non_billable: Whether billing was independently waived by the server.

    Returns:
        A request for issuer approval, or None for an unsupported dispatch.
    """
    if not isinstance(credential, str) or not _GRANT_PATTERN.fullmatch(credential):
        return None

    path = scope["path"]
    headers = Headers(raw=scope.get("headers", []))
    for name in (
        "authorization",
        "x-roboflow-workflow-id",
        "x-roboflow-workflow-dispatch",
    ):
        if len(headers.getlist(name)) > 1:
            return None

    workflow_id = headers.get("x-roboflow-workflow-id", "")
    if scope["method"] != "POST" or not re.fullmatch(r"[!-~]+", workflow_id):
        return None

    operation = _OPERATIONS.get(path)
    if re.fullmatch(r"/inference_pipelines/[\w-]+/terminate", path):
        operation = "terminate"
    if not operation or non_billable != (operation in _NON_BILLABLE):
        return None

    # Authentication, billing and execution must read the same credential and intent.
    query = QueryParams(scope.get("query_string", b""))
    if "api_key" in query or "workflow_id" in query:
        return None
    for name in ("countinference", "service_secret"):
        if name in body or len(query.getlist(name)) > 1:
            return None
    if not non_billable and (
        "service_secret" in query
        or query.get("countinference", "true").lower() != "true"
    ):
        return None
    if operation in {"run", "stream", "describe"}:
        if body.get("api_key") != credential or "authorization" in headers:
            return None
    elif "api_key" in body or headers.get("authorization") != f"Bearer {credential}":
        return None

    if body.get("workflow_id", workflow_id) != workflow_id:
        return None
    if operation == "run" and (
        body.get("workflow_id") != workflow_id
        or not isinstance(body.get("specification"), dict)
    ):
        return None
    if operation == "stream":
        configuration = body.get("workflow_configuration")
        if (
            not isinstance(configuration, dict)
            or not isinstance(configuration.get("workflow_specification"), dict)
            or "workflow_id" in configuration
            or "workspace_name" in configuration
        ):
            return None

    return WorkflowDispatch(
        credential=credential, workflow_id=workflow_id, operation=operation
    )
