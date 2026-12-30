"""Outbound credential policy shared by both independently packaged servers."""

import re
from typing import Optional
from urllib.parse import parse_qs, urlsplit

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
    "inferenceproxy/seg-preview",
    "inferenceproxy/sam3-pvs",
}


def is_workflow_grant(api_key: Optional[str]) -> bool:
    """Select the stricter policy for a reserved workflow credential.

    Args:
        api_key: Credential supplied with the request.

    Returns:
        Whether the key uses the workflow prefix. Only the issuer can authorize it.
    """
    return isinstance(api_key, str) and api_key.startswith("wfgr_")


def direct_workflow_endpoint(api_base_url: str, url: str, path: str) -> bool:
    """Check a fixed endpoint before sending a credential over verified TLS.

    Args:
        api_base_url: Configured platform base URL.
        url: Actual outbound URL after any gateway rewrite.
        path: Expected relative endpoint, including any fixed query.

    Returns:
        True for the exact HTTPS endpoint without embedded credentials.
    """
    try:
        base = urlsplit(api_base_url)
    except ValueError:
        return False
    return bool(
        base.scheme == "https"
        and base.hostname
        and base.username is None
        and not base.query
        and not base.fragment
        and url == f"{api_base_url.rstrip('/')}/{path}"
    )


class WorkflowSegmentationError(ValueError):
    """A delegated segmentation refusal with no upstream response content."""

    def __init__(self, status_code: int) -> None:
        """Keep only the status needed by the HTTP endpoint.

        Args:
            status_code: Client error or authorization decision.
        """
        self.status_code = status_code
        super().__init__("Delegated segmentation refused")


def segmentation_payload(payload: dict) -> dict:
    """Prepare a delegated SAM3 request for the single-image proxy.

    Args:
        payload: Remote SAM3 payload including optional telemetry fields.

    Returns:
        The proxy body without caller-controlled source metadata.

    Raises:
        WorkflowSegmentationError: If the request does not contain one inline image.
    """
    image = payload.get("image")
    if (
        not isinstance(image, dict)
        or image.get("type") != "base64"
        or not isinstance(image.get("value"), str)
        or not image["value"]
    ):
        raise WorkflowSegmentationError(400)
    return {
        key: value
        for key, value in payload.items()
        if key not in {"source", "source_info"} and value is not None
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
        or not url.startswith(prefix)
        or not direct_workflow_endpoint(api_base_url, wrapped_url, url[len(prefix) :])
        or target.fragment
        or "api_key" in parse_qs(target.query, keep_blank_values=True)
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
