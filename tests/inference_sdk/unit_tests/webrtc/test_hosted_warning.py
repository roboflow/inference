"""Keep hosted deprecation notices scoped to managed WebRTC session creation."""

import warnings
from unittest.mock import Mock, patch

import pytest

from inference_sdk.config import InferenceSDKDeprecationWarning
from inference_sdk.webrtc.client import WebRTCClient


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://serverless.roboflow.com/", 1),
        ("https://SERVERLESS.ROBOFLOW.EU:443", 1),
        ("https://serverless.roboflow.one", 1),
        ("https://serverless.roboflow-eu.one", 1),
        ("http://localhost:9001", 0),
        ("http://192.168.1.1:9001", 0),
        ("https://serverless.roboflow.com.example.org", 0),
        ("https://example.roboflow.cloud", 0),
    ],
)
def test_warning_once_per_hosted_client(url, expected):
    client = WebRTCClient(api_url=url, api_key="test")
    with warnings.catch_warnings(record=True) as seen, patch(
        "inference_sdk.webrtc.client.WebRTCSession"
    ) as session:
        warnings.simplefilter("always")
        client.stream(Mock(), workflow="workflow", workspace="demo")
        client.stream(Mock(), model_id="project/1", task_type="object-detection")

    assert session.call_count == 2
    notices = [item for item in seen if issubclass(item.category, FutureWarning)]
    assert len(notices) == expected
    if expected:
        assert issubclass(notices[0].category, InferenceSDKDeprecationWarning)
        assert "Cloud Streaming" in str(notices[0].message)
        assert "Cloud Jobs" in str(notices[0].message)
        assert "/cloud-jobs" in str(notices[0].message)
        for source in ("ManualSource", "MJPEGSource", "LocalStreamSource"):
            assert source in str(notices[0].message)
