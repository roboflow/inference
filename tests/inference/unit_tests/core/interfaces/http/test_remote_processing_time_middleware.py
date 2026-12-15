import json
from typing import Optional
from unittest.mock import patch

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from inference.core.interfaces.http.request_metrics import (
    REMOTE_PROCESSING_TIME_HEADER,
    REMOTE_PROCESSING_TIMES_HEADER,
    GCPServerlessMiddleware,
)
from inference_sdk.config import (
    INTERNAL_REMOTE_EXEC_REQ_VERIFIED_HEADER,
    PROCESSING_TIME_HEADER,
    apply_duration_minimum,
    remote_processing_times,
)

REQUEST_METRICS_MODULE = "inference.core.interfaces.http.request_metrics"


def _endpoint_that_adds_remote_times(request):
    """Simulates a workflow that records remote processing times."""
    collector = remote_processing_times.get()
    if collector is not None:
        collector.add(0.5, model_id="yolov8")
        collector.add(0.3, model_id="clip")
    return PlainTextResponse("OK")


def _endpoint_no_remote_times(request):
    """Simulates a request with no remote calls."""
    return PlainTextResponse("OK")


def _endpoint_that_adds_remote_model_metadata(request):
    collector = remote_processing_times.get()
    if collector is None:
        return PlainTextResponse("missing")
    collector.add_model_ids(["remote-model/1"])
    collector.record_cold_start(load_time=0.4, model_id="remote-model/1")
    return PlainTextResponse(str(collector.snapshot_cold_start_count()))


def _create_app(routes):
    app = Starlette(routes=routes)
    app.add_middleware(GCPServerlessMiddleware)
    return app


@patch(
    f"{REQUEST_METRICS_MODULE}.WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING",
    True,
)
class TestGCPServerlessMiddlewareRemoteProcessingTimes:
    def test_adds_remote_processing_time_headers_when_times_collected(self) -> None:
        # given
        app = _create_app(
            [Route("/workflow", endpoint=_endpoint_that_adds_remote_times)]
        )
        client = TestClient(app)

        # when
        response = client.get("/workflow")

        # then
        assert response.status_code == 200
        assert REMOTE_PROCESSING_TIME_HEADER in response.headers
        assert REMOTE_PROCESSING_TIMES_HEADER in response.headers
        total = float(response.headers[REMOTE_PROCESSING_TIME_HEADER])
        assert abs(total - 0.8) < 1e-9
        times = json.loads(response.headers[REMOTE_PROCESSING_TIMES_HEADER])
        assert len(times) == 2
        assert times[0] == {"m": "yolov8", "t": 0.5}
        assert times[1] == {"m": "clip", "t": 0.3}

    def test_no_remote_headers_when_no_times_collected(self) -> None:
        # given
        app = _create_app([Route("/workflow", endpoint=_endpoint_no_remote_times)])
        client = TestClient(app)

        # when
        response = client.get("/workflow")

        # then
        assert response.status_code == 200
        assert REMOTE_PROCESSING_TIME_HEADER not in response.headers
        assert REMOTE_PROCESSING_TIMES_HEADER not in response.headers

    def test_processing_time_header_always_present(self) -> None:
        # given
        app = _create_app([Route("/workflow", endpoint=_endpoint_no_remote_times)])
        client = TestClient(app)

        # when
        response = client.get("/workflow")

        # then
        assert PROCESSING_TIME_HEADER in response.headers
        assert float(response.headers[PROCESSING_TIME_HEADER]) >= 0

    def test_omits_detail_header_when_json_exceeds_size_limit(self) -> None:
        # given - endpoint that adds many entries to exceed 4KB
        def _endpoint_many_times(request):
            collector = remote_processing_times.get()
            if collector is not None:
                for i in range(200):
                    collector.add(0.123456789, model_id=f"model_with_long_name_{i:04d}")
            return PlainTextResponse("OK")

        app = _create_app([Route("/workflow", endpoint=_endpoint_many_times)])
        client = TestClient(app)

        # when
        response = client.get("/workflow")

        # then - total header always present, detail header omitted if too large
        assert response.status_code == 200
        assert REMOTE_PROCESSING_TIME_HEADER in response.headers
        assert REMOTE_PROCESSING_TIMES_HEADER not in response.headers


@patch(
    f"{REQUEST_METRICS_MODULE}.WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING",
    False,
)
class TestGCPServerlessMiddlewareWithForwardingDisabled:
    def test_no_remote_headers_when_forwarding_disabled(self) -> None:
        # given
        app = _create_app(
            [Route("/workflow", endpoint=_endpoint_that_adds_remote_times)]
        )
        client = TestClient(app)

        # when
        response = client.get("/workflow")

        # then
        assert response.status_code == 200
        assert REMOTE_PROCESSING_TIME_HEADER not in response.headers
        assert REMOTE_PROCESSING_TIMES_HEADER not in response.headers
        # Wall-clock time still present
        assert PROCESSING_TIME_HEADER in response.headers

    def test_collector_stays_available_for_model_metadata(self) -> None:
        # given
        app = _create_app(
            [Route("/workflow", endpoint=_endpoint_that_adds_remote_model_metadata)]
        )
        client = TestClient(app)

        # when
        response = client.get("/workflow")

        # then
        assert response.status_code == 200
        assert response.text == "1"
        assert REMOTE_PROCESSING_TIME_HEADER not in response.headers
        assert REMOTE_PROCESSING_TIMES_HEADER not in response.headers


def _endpoint_read_duration_minimum(request):
    """Returns the current value of apply_duration_minimum."""
    value = apply_duration_minimum.get()
    return PlainTextResponse(str(value))


@patch(
    f"{REQUEST_METRICS_MODULE}.WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING",
    True,
)
class TestApplyDurationMinimumContextVar:
    def test_direct_request_sets_apply_duration_minimum_true(self) -> None:
        """A request without the internal execution header should set
        apply_duration_minimum=True (floor should apply)."""
        from inference_sdk.config import INTERNAL_REMOTE_EXEC_REQ_HEADER

        app = _create_app([Route("/infer", endpoint=_endpoint_read_duration_minimum)])
        client = TestClient(app)
        response = client.get("/infer")
        assert response.status_code == 200
        assert response.text == "True"
        assert response.headers[INTERNAL_REMOTE_EXEC_REQ_VERIFIED_HEADER] == "false"

    @patch(
        f"{REQUEST_METRICS_MODULE}.ROBOFLOW_INTERNAL_SERVICE_SECRET",
        "test-secret-123",
    )
    def test_verified_internal_request_sets_apply_duration_minimum_false(self) -> None:
        """A request with a valid internal execution header should set
        apply_duration_minimum=False (floor should NOT apply)."""
        from inference_sdk.config import INTERNAL_REMOTE_EXEC_REQ_HEADER

        app = _create_app([Route("/infer", endpoint=_endpoint_read_duration_minimum)])
        client = TestClient(app)
        response = client.get(
            "/infer",
            headers={INTERNAL_REMOTE_EXEC_REQ_HEADER: "test-secret-123"},
        )
        assert response.status_code == 200
        assert response.text == "False"
        assert response.headers[INTERNAL_REMOTE_EXEC_REQ_VERIFIED_HEADER] == "true"

    @patch(
        f"{REQUEST_METRICS_MODULE}.ROBOFLOW_INTERNAL_SERVICE_SECRET",
        "test-secret-123",
    )
    def test_wrong_secret_sets_apply_duration_minimum_true(self) -> None:
        """A request with an invalid secret should still set
        apply_duration_minimum=True (floor should apply)."""
        from inference_sdk.config import INTERNAL_REMOTE_EXEC_REQ_HEADER

        app = _create_app([Route("/infer", endpoint=_endpoint_read_duration_minimum)])
        client = TestClient(app)
        response = client.get(
            "/infer",
            headers={INTERNAL_REMOTE_EXEC_REQ_HEADER: "wrong-secret"},
        )
        assert response.status_code == 200
        assert response.text == "True"
        assert response.headers[INTERNAL_REMOTE_EXEC_REQ_VERIFIED_HEADER] == "false"

    @patch(
        f"{REQUEST_METRICS_MODULE}.ROBOFLOW_INTERNAL_SERVICE_SECRET",
        None,
    )
    def test_no_secret_configured_sets_apply_duration_minimum_true(self) -> None:
        """When ROBOFLOW_INTERNAL_SERVICE_SECRET is not configured,
        apply_duration_minimum should be True regardless of header."""
        from inference_sdk.config import INTERNAL_REMOTE_EXEC_REQ_HEADER

        app = _create_app([Route("/infer", endpoint=_endpoint_read_duration_minimum)])
        client = TestClient(app)
        response = client.get(
            "/infer",
            headers={INTERNAL_REMOTE_EXEC_REQ_HEADER: "some-value"},
        )
        assert response.status_code == 200
        assert response.text == "True"
        assert response.headers[INTERNAL_REMOTE_EXEC_REQ_VERIFIED_HEADER] == "false"


@pytest.mark.parametrize(
    "primary_secret,secondary_secret,supplied_header,expected_verified",
    [
        ("primary", "secondary", "primary", True),
        ("primary", "secondary", "secondary", True),
        ("primary", "secondary", "wrong-secret", False),
        ("primary", "secondary", "", False),
        ("primary", "secondary", None, False),
        ("primary", None, "primary", True),
        ("primary", None, "secondary", False),
        ("primary", "", "", False),
        (None, "", "", False),
        ("", "", "", False),
    ],
)
@patch(
    f"{REQUEST_METRICS_MODULE}.WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING",
    True,
)
def test_internal_header_is_verified_against_primary_or_secondary_secret(
    primary_secret: Optional[str],
    secondary_secret: Optional[str],
    supplied_header: Optional[str],
    expected_verified: bool,
) -> None:
    from inference_sdk.config import INTERNAL_REMOTE_EXEC_REQ_HEADER

    headers = (
        {}
        if supplied_header is None
        else {INTERNAL_REMOTE_EXEC_REQ_HEADER: supplied_header}
    )
    with patch(
        f"{REQUEST_METRICS_MODULE}.ROBOFLOW_INTERNAL_SERVICE_SECRET",
        primary_secret,
    ), patch(
        f"{REQUEST_METRICS_MODULE}.ROBOFLOW_INTERNAL_SERVICE_SECRET_SECONDARY",
        secondary_secret,
    ):
        app = _create_app([Route("/infer", endpoint=_endpoint_read_duration_minimum)])
        response = TestClient(app).get("/infer", headers=headers)

    assert response.status_code == 200
    assert response.text == str(not expected_verified)
    assert response.headers[INTERNAL_REMOTE_EXEC_REQ_VERIFIED_HEADER] == (
        "true" if expected_verified else "false"
    )


@pytest.mark.parametrize(
    "supplied_header,expected_warnings",
    [
        ("primary", []),
        (
            "secondary",
            [
                "Request matched the secondary value of ROBOFLOW_INTERNAL_SERVICE_SECRET."
            ],
        ),
    ],
)
@patch(
    f"{REQUEST_METRICS_MODULE}.WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING",
    True,
)
def test_internal_header_logs_only_secondary_matches(
    monkeypatch, supplied_header: str, expected_warnings: list
) -> None:
    from inference.core.utils import credentials
    from inference_sdk.config import INTERNAL_REMOTE_EXEC_REQ_HEADER

    monkeypatch.setattr(credentials, "_last_secondary_match_log", {})
    with patch(
        f"{REQUEST_METRICS_MODULE}.ROBOFLOW_INTERNAL_SERVICE_SECRET", "primary"
    ), patch(
        f"{REQUEST_METRICS_MODULE}.ROBOFLOW_INTERNAL_SERVICE_SECRET_SECONDARY",
        "secondary",
    ), patch.object(
        credentials, "logger"
    ) as logger:
        app = _create_app([Route("/infer", endpoint=_endpoint_read_duration_minimum)])
        response = TestClient(app).get(
            "/infer", headers={INTERNAL_REMOTE_EXEC_REQ_HEADER: supplied_header}
        )

    assert response.text == "False"
    warnings = [call.args[0] for call in logger.warning.call_args_list]
    assert warnings == expected_warnings
