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
