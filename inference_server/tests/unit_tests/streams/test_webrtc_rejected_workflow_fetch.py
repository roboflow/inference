from queue import Queue
from types import SimpleNamespace

import pytest
from streamvision.stream_manager.manager_app import inference_pipeline_manager
from streamvision.stream_manager.manager_app.inference_pipeline_manager import (
    InferencePipelineManager,
)

from inference_server.legacy.errors import LegacyHTTPError
from inference_server.streams.host import SERVER_PIPELINE_HOST_DESCRIPTOR
from inference_server.workflows import host as workflows_host

WEBRTC_PAYLOAD = {
    "type": "webrtc",
    "video_configuration": {
        "type": "VideoConfiguration",
        "video_reference": "rtsp://localhost/stream",
    },
    "processing_configuration": {
        "type": "WorkflowConfiguration",
        "workspace_name": "ws",
        "workflow_id": "wf",
    },
    "webrtc_offer": {"type": "offer", "sdp": "offer-sdp"},
    "api_key": "key-1",
}


class _FakePeerConnection:
    def __init__(self):
        self.localDescription = SimpleNamespace(type="answer", sdp="answer-sdp")
        self.video_transform_track = object()
        self._consumers_signalled = False
        self.close_calls = 0

    async def close(self):
        self.close_calls += 1
        self._consumers_signalled = True


def _start_webrtc_with_failing_fetch(monkeypatch, status_code):
    def failing_fetch(**kwargs):
        raise LegacyHTTPError(status_code, "platform failure")

    peer_connection = _FakePeerConnection()

    async def fake_init_rtc_peer_connection(**kwargs):
        return peer_connection

    monkeypatch.setattr(workflows_host, "get_workflow_specification", failing_fetch)
    monkeypatch.setattr(
        inference_pipeline_manager,
        "init_rtc_peer_connection",
        fake_init_rtc_peer_connection,
    )
    responses = Queue()
    manager = InferencePipelineManager.init(
        pipeline_id="pipe-1",
        command_queue=Queue(),
        responses_queue=responses,
        host_descriptor=SERVER_PIPELINE_HOST_DESCRIPTOR,
    )
    manager._handle_command(request_id="req-1", payload=WEBRTC_PAYLOAD)
    answered = [responses.get_nowait(), responses.get_nowait()]

    return manager, peer_connection, answered


@pytest.mark.parametrize(
    "status_code, expected_error_type",
    [(401, "authorisation_error"), (404, "not_found")],
)
def test_rejected_workflow_fetch_closes_the_webrtc_peer_connection_after_the_answer(
    monkeypatch, status_code, expected_error_type
):
    manager, peer_connection, answered = _start_webrtc_with_failing_fetch(
        monkeypatch, status_code
    )

    (first_id, answer), (second_id, failure) = answered
    assert first_id == second_id == "req-1"
    assert answer["status"] == "success"
    assert answer["sdp"] == "answer-sdp"
    assert answer["type"] == "answer"
    assert failure["error_type"] == expected_error_type
    assert peer_connection.close_calls == 1
    assert manager._stop is True
    assert manager._inference_pipeline is None
    assert manager._host is None
