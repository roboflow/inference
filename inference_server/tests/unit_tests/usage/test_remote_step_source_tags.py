import asyncio
import base64
import io
import json
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest
import requests
from fastapi import Request
from PIL import Image

from inference_sdk.config import usage_source_tags
from inference_sdk.http.utils import executors
from inference_server.usage.request_hook import report_request_usage
from tests.unit_tests.legacy.conftest import FakeGateway

DETECTION_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/roboflow_object_detection_model@v2",
            "name": "det",
            "image": "$inputs.image",
            "model_id": "ds/1",
        }
    ],
    "outputs": [
        {
            "type": "JsonField",
            "name": "predictions",
            "selector": "$steps.det.predictions",
        }
    ],
}
REMOTE_PREDICTION = {
    "predictions": [
        {
            "x": 2.0,
            "y": 3.0,
            "width": 2.0,
            "height": 4.0,
            "confidence": 0.9,
            "class": "cat",
            "class_id": 0,
            "detection_id": "d1",
        }
    ],
    "image": {"width": 8, "height": 6},
}
SOURCE_KEYS = ("source", "source_info", "source_info_origin")
BLOCK_SOURCE = {"source": "workflow-execution"}


def _jpeg_b64():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return base64.b64encode(buffer.getvalue()).decode()


def _remote_response():
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(REMOTE_PREDICTION).encode("utf-8")

    return response


@pytest.fixture
def outbound_calls(monkeypatch):
    from roboflow_workflows.core_steps.common.entities import StepExecutionMode

    from inference_server.workflows import execution

    build_init_parameters = execution.build_init_parameters
    monkeypatch.setattr(
        execution,
        "build_init_parameters",
        lambda **kwargs: build_init_parameters(
            **kwargs, step_execution_mode=StepExecutionMode.REMOTE
        ),
    )
    calls = []

    def _send(requests_data, request_method):
        calls.extend(requests_data)
        return [_remote_response() for _ in requests_data]

    monkeypatch.setattr(executors, "make_parallel_requests", _send)

    return calls


@pytest.fixture
def remote_client(usage_client, outbound_calls):
    return usage_client(FakeGateway())


def _run(client, query=None, body_fields=None):
    path = "/workflows/run"
    if query:
        path = f"{path}?{urlencode(query)}"
    payload = {
        "specification": DETECTION_WF,
        "inputs": {"image": {"type": "base64", "value": _jpeg_b64()}},
        "api_key": "k",
        **(body_fields or {}),
    }

    response = client.post(path, json=payload)

    assert response.status_code == 200, response.text
    predictions = response.json()["outputs"][0]["predictions"]
    assert predictions["predictions"][0]["class"] == "cat"

    return response


def _source_parameters(call):
    parameters = call.parameters or {}
    source_parameters = {
        key: parameters[key] for key in SOURCE_KEYS if key in parameters
    }

    return source_parameters


def test_request_source_tags_reach_the_remote_step_call(remote_client, outbound_calls):
    _run(remote_client, query={"source": "app", "source_info": "svc"})

    assert len(outbound_calls) == 1
    assert _source_parameters(outbound_calls[0]) == {
        "source": "app",
        "source_info": "svc",
        "source_info_origin": "context",
    }


@pytest.mark.parametrize(
    "path", ["/workflows/run", "/infer/workflows", "/ws/workflows/wf"]
)
def test_every_workflow_run_route_forwards_the_query_source_info(
    remote_client, outbound_calls, monkeypatch, path
):
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: DETECTION_WF,
    )
    payload = {
        "inputs": {"image": {"type": "base64", "value": _jpeg_b64()}},
        "api_key": "k",
    }
    if path != "/ws/workflows/wf":
        payload["specification"] = DETECTION_WF

    response = remote_client.post(f"{path}?source_info=workflowEvals", json=payload)

    assert response.status_code == 200, response.text
    assert _source_parameters(outbound_calls[0]) == {
        **BLOCK_SOURCE,
        "source_info": "workflowEvals",
        "source_info_origin": "context",
    }


def test_forwarded_source_info_is_the_one_the_request_row_records(
    remote_client, outbound_calls, usage_collector
):
    _run(
        remote_client,
        query={"source_info": "svc"},
        body_fields={"source": "body-app", "source_info": "body-svc"},
    )

    request_rows = [row for row in usage_collector.rows if row["category"] == "request"]
    assert len(request_rows) == 1
    recorded = request_rows[0]["resource_details"]["source_info"]
    assert recorded == "svc"
    assert _source_parameters(outbound_calls[0]) == {
        **BLOCK_SOURCE,
        "source_info": recorded,
        "source_info_origin": "context",
    }


def test_external_source_is_not_forwarded(remote_client, outbound_calls):
    _run(remote_client, query={"source": "external"})

    assert _source_parameters(outbound_calls[0]) == BLOCK_SOURCE


def test_untagged_request_adds_no_source_parameters(remote_client, outbound_calls):
    _run(remote_client)

    assert _source_parameters(outbound_calls[0]) == BLOCK_SOURCE


def test_tags_of_one_request_do_not_leak_into_the_next(remote_client, outbound_calls):
    _run(remote_client, query={"source": "app", "source_info": "svc"})
    _run(remote_client)

    assert len(outbound_calls) == 2
    assert _source_parameters(outbound_calls[0])["source"] == "app"
    assert _source_parameters(outbound_calls[1]) == BLOCK_SOURCE
    assert usage_source_tags.get() == {}


def _returning():
    return {"ok": True}


def _raising():
    raise ValueError("boom")


def _cancelled():
    raise asyncio.CancelledError()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome, expected_error",
    [(_returning, None), (_raising, ValueError), (_cancelled, asyncio.CancelledError)],
)
async def test_handler_sees_the_request_tags_and_the_previous_value_comes_back(
    usage_collector, outcome, expected_error
):
    sentinel = {"source": "outer"}
    token = usage_source_tags.set(sentinel)
    seen = []

    async def handler(request: Request):
        seen.append(usage_source_tags.get())
        return outcome()

    request = Request(
        {
            "type": "http",
            "app": SimpleNamespace(
                state=SimpleNamespace(usage_collector=usage_collector)
            ),
            "query_string": b"api_key=k&source=app&source_info=svc",
            "headers": [],
        }
    )
    try:
        if expected_error is None:
            await report_request_usage(handler)(request=request)
        else:
            with pytest.raises(expected_error):
                await report_request_usage(handler)(request=request)

        assert seen == [{"source": "app", "source_info": "svc"}]
        assert usage_source_tags.get() is sentinel
    finally:
        usage_source_tags.reset(token)
