from unittest.mock import MagicMock, patch

import pytest
from roboflow_workflows.core_steps.models.foundation.segment_anything_common import (
    proxy,
)


@pytest.mark.parametrize(
    "path", ["inferenceproxy/seg-preview", "inferenceproxy/sam3-pvs"]
)
def test_grant_uses_platform_client_and_never_masks_refusal(path):
    client = MagicMock()
    payload = {"image": {"type": "base64", "value": "aGVsbG8="}}
    client.post.side_effect = PermissionError()
    with patch.object(proxy.requests, "post") as post:
        with pytest.raises(PermissionError):
            proxy.post_segmentation(
                client, path, "wfgr_test", payload, allow_empty_on_error=True
            )
        client.post.assert_called_once_with(
            endpoint=path, api_key="wfgr_test", payload=payload
        )
        client.wrap_url.assert_not_called()
        post.assert_not_called()


def test_ordinary_preview_still_allows_empty_result_on_error():
    client = MagicMock()
    with patch.object(proxy.requests, "post", side_effect=TimeoutError):
        result = proxy.post_segmentation(
            client,
            "inferenceproxy/seg-preview",
            "ordinary",
            {},
            allow_empty_on_error=True,
        )
    assert result == {"prompt_results": []}
    client.post.assert_not_called()
    assert client.wrap_url.call_args.args[0].endswith(
        "/inferenceproxy/seg-preview?api_key=ordinary"
    )
