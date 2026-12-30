"""Segmentation transport shared by the tensor and array workflow blocks."""

from typing import Optional

import requests
from roboflow_workflows.environment import (
    API_BASE_URL,
    ROBOFLOW_INTERNAL_SERVICE_NAME,
    ROBOFLOW_INTERNAL_SERVICE_SECRET,
)
from roboflow_workflows.prototypes.platform_client import RoboflowPlatformClient


def post_segmentation(
    client: RoboflowPlatformClient,
    endpoint: str,
    api_key: Optional[str],
    payload: dict,
    *,
    allow_empty_on_error: bool = False,
) -> dict:
    """Run segmentation using the hosted client for delegated credentials.

    Args:
        client: Platform client supplied by the engine.
        endpoint: Relative segmentation proxy path.
        api_key: Workflow credential or ordinary API key.
        payload: Image and prompts.
        allow_empty_on_error: Preserve ordinary Seg Preview error handling.

    Returns:
        The proxy reply, or empty results for legacy best-effort previews.
    """
    if api_key and api_key.startswith("wfgr_"):
        # A denied delegated request must never look like a successful empty mask.
        return client.post(endpoint=endpoint, api_key=api_key, payload=payload)

    try:
        headers = {"Content-Type": "application/json"}
        if ROBOFLOW_INTERNAL_SERVICE_NAME:
            headers["X-Roboflow-Internal-Service-Name"] = ROBOFLOW_INTERNAL_SERVICE_NAME
        if ROBOFLOW_INTERNAL_SERVICE_SECRET:
            headers["X-Roboflow-Internal-Service-Secret"] = (
                ROBOFLOW_INTERNAL_SERVICE_SECRET
            )
        response = requests.post(
            client.wrap_url(f"{API_BASE_URL}/{endpoint}?api_key={api_key}"),
            json=payload,
            headers=client.build_api_headers(explicit_headers=headers),
            timeout=60,
        )
        response.raise_for_status()
        return response.json()
    except Exception:
        if allow_empty_on_error:
            return {"prompt_results": []}
        raise
