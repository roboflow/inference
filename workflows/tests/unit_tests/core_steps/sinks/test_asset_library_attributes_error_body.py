from unittest import mock

import pytest
from roboflow_workflows.core_steps.sinks.roboflow.asset_library_attributes.v1 import (
    _extract_response_body,
)


def test_extract_response_body_from_suppressed_context() -> None:
    fake_response = mock.MagicMock()
    fake_response.json.return_value = {"detail": "invalid field"}
    inner = Exception("HTTP 400")
    inner.response = fake_response

    with pytest.raises(RuntimeError) as caught:
        try:
            raise inner
        except Exception:
            raise RuntimeError("wrapped") from None

    assert caught.value.__cause__ is None
    assert "invalid field" in _extract_response_body(caught.value)
