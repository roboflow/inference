from queue import Queue

import pytest
from streamvision.stream_manager.manager_app.inference_pipeline_manager import (
    InferencePipelineManager,
)

from inference_server.legacy.errors import LegacyHTTPError
from inference_server.streams.host import SERVER_PIPELINE_HOST_DESCRIPTOR
from inference_server.workflows import host as workflows_host

NAMED_WORKFLOW_PAYLOAD = {
    "type": "init",
    "video_configuration": {
        "type": "VideoConfiguration",
        "video_reference": "rtsp://localhost/stream",
    },
    "processing_configuration": {
        "type": "WorkflowConfiguration",
        "workspace_name": "ws",
        "workflow_id": "wf",
    },
    "api_key": "key-1",
}


def _initialise_with_failing_fetch(monkeypatch, error):
    def failing_fetch(**kwargs):
        raise error

    monkeypatch.setattr(workflows_host, "get_workflow_specification", failing_fetch)
    responses = Queue()
    manager = InferencePipelineManager.init(
        pipeline_id="pipe-1",
        command_queue=Queue(),
        responses_queue=responses,
        host_descriptor=SERVER_PIPELINE_HOST_DESCRIPTOR,
    )
    try:
        manager._handle_command(request_id="req-1", payload=NAMED_WORKFLOW_PAYLOAD)
    finally:
        manager._close_host()
    request_id, response = responses.get_nowait()

    assert request_id == "req-1"
    return response


@pytest.mark.parametrize(
    "status_code, expected_error_type",
    [
        (401, "authorisation_error"),
        (404, "not_found"),
        (504, "operation_error"),
        (503, "operation_error"),
    ],
)
def test_failed_named_workflow_fetch_is_reported_with_the_legacy_error_type(
    monkeypatch, status_code, expected_error_type
):
    response = _initialise_with_failing_fetch(
        monkeypatch, LegacyHTTPError(status_code, "platform failure")
    )

    assert response["error_type"] == expected_error_type


def test_timed_out_fetch_is_reported_as_a_timeout(monkeypatch):
    response = _initialise_with_failing_fetch(
        monkeypatch, LegacyHTTPError(504, "platform failure")
    )

    assert response["public_error_message"] == (
        "Timed out connecting to Roboflow API during pipeline initialisation. "
        "Set ROBOFLOW_API_REQUEST_TIMEOUT to control the timeout."
    )


def test_unreachable_platform_is_reported_as_a_connection_failure(monkeypatch):
    response = _initialise_with_failing_fetch(
        monkeypatch, LegacyHTTPError(503, "platform failure")
    )

    assert response["public_error_message"] == (
        "Could not connect to Roboflow API during pipeline initialisation. "
        "Check network connectivity."
    )


@pytest.mark.parametrize("status_code", [402, 403, 423, 429, 502])
def test_other_failed_fetch_statuses_stay_internal_errors(monkeypatch, status_code):
    response = _initialise_with_failing_fetch(
        monkeypatch, LegacyHTTPError(status_code, "platform failure")
    )

    assert response["error_type"] == "internal_error"
