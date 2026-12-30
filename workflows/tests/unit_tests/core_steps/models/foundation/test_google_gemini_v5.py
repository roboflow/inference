"""Tests for the Google Gemini v5 block (v4 + token-usage outputs).

The v1-v4 behavior suite lives in ``test_google_gemini.py``; this file
covers the v5 delta: ``input_tokens`` / ``output_tokens`` outputs on both
the proxied and direct execution paths. ``output_tokens`` includes
Gemini's ``thoughtsTokenCount`` (billing parity).
"""

from unittest.mock import Mock, patch

import pytest
from roboflow_workflows.core_steps.models.foundation.google_gemini.v5 import (
    _execute_direct_gemini_request,
    _execute_proxied_gemini_request,
)

from tests.unit_tests.prototypes.platform_client_double import RecordingPlatformClient

platform_client = RecordingPlatformClient()


@pytest.fixture(autouse=True)
def _reset_platform_client():
    platform_client.reset()


_GEMINI_OK = {
    "candidates": [
        {
            "content": {"parts": [{"text": "ok"}]},
            "finishReason": "STOP",
        }
    ]
}


def test_proxied_request_returns_usage_and_none_when_omitted() -> None:
    mock_post = platform_client.post_mock

    def call():
        return _execute_proxied_gemini_request(
            roboflow_api_key="rf_api_key",
            platform_client=platform_client,
            google_api_key="rf_key:account",
            prompt={"contents": {"parts": [{"text": "test"}]}},
            model_version="gemini-2.5-pro",
        )

    # thoughtsTokenCount is folded into output_tokens (billing parity)
    mock_post.return_value = {
        **_GEMINI_OK,
        "usageMetadata": {
            "promptTokenCount": 15,
            "candidatesTokenCount": 6,
            "thoughtsTokenCount": 4,
        },
    }
    assert call() == ("ok", 15, 10)

    mock_post.return_value = _GEMINI_OK
    assert call() == ("ok", None, None)


@patch("roboflow_workflows.core_steps.models.foundation.google_gemini.v5.requests.post")
def test_direct_request_returns_usage(mock_post: Mock) -> None:
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        **_GEMINI_OK,
        "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 2},
    }
    mock_post.return_value = mock_response

    result = _execute_direct_gemini_request(
        google_api_key="user-google-key",
        prompt={"contents": {"parts": [{"text": "test"}]}},
        model_version="gemini-2.5-pro",
    )

    assert result == ("ok", 8, 2)
    mock_post.assert_called_once_with(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-pro:generateContent",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": "user-google-key",
        },
        json={"contents": {"parts": [{"text": "test"}]}},
        timeout=300,
    )
